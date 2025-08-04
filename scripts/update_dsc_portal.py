import pandas as pd
import numpy as np
import chardet
import logging
import os
import json
import argparse
import h3

"""
update_dsc_portal.py
Given a raw corals database CSV-format file, produces 3 output files to support the Deep-sea Corals Portal:
  * scientific_names.json: list of unique values in the ScientificName field
  * DSCRTP_NatDB_FeatureLayer.csv: CSV-format data file to update the hosted feature layer of points
  * h3_summary.csv: CSV-format data file to update the hosted feature layer of H3 hexbins    
"""


def calc_h3(row, level=1):
    return h3.geo_to_h3(row['Latitude'], row['Longitude'], level)


def calc_centroid_lat(row):
    return round(h3.h3_to_geo(row['h3'])[0], 5)


def calc_centroid_lon(row):
    return round(h3.h3_to_geo(row['h3'])[1], 5)


def add_h3_index(df, column_name, level=1):
    df[column_name] = df.apply(lambda row: calc_h3(row, level), axis=1)


def add_centroid_lat(df):
    df['latitude'] = df.apply(lambda row: calc_centroid_lat(row), axis=1)


def add_centroid_lon(df):
    df['longitude'] = df.apply(lambda row: calc_centroid_lon(row), axis=1)


def get_charset(filename):
    with open(filename, 'rb') as rawdata:
        result = chardet.detect(rawdata.read(100000))
    return result['encoding']


def substitute_ocean_values(df):
    ocean_lut = {value: i for i, value in enumerate(np.sort(df['Ocean'].unique()))}
    df['Ocean'] = df['Ocean'].map(ocean_lut)
    logging.info('Ocean codes:')
    logging.info(ocean_lut)


def substitute_fmc_values(df):
    fmc_lut = {value: i for i, value in enumerate(np.sort(df['FishCouncilRegion'].unique()))}
    df['FishCouncilRegion'] = df['FishCouncilRegion'].map(fmc_lut)
    logging.info('FishCouncilRegion codes:')
    logging.info(fmc_lut)


def write_out_scientific_names(data, filepath):
    """given a DataFrame and file path, write all unique values from the ScientificName column"""

    with open(filepath, "w") as outfile:
        outfile.write(json.dumps(sorted(data['ScientificName'].unique())))


def write_out_hexbins(data, filepath):
    """given a DataFrame and file path, write out a CSV file with one record per unique H3 value"""

    # create new DataFrame initialized with counts per hexbin
    df2 = pd.DataFrame({'counts': data['h3'].value_counts().sort_index()})
    # convert index values to column
    df2.reset_index(inplace=True)
    df2.rename(columns={'index': 'h3'}, inplace=True)

    df2 = df2.assign(
        min_depth=data.groupby(['h3'])['DepthInMeters'].min().values,
        max_depth=data.groupby(['h3'])['DepthInMeters'].max().values,
        salinity=data.groupby(['h3'])['Salinity'].median().values,
        min_salinity=data.groupby(['h3'])['Salinity'].min().values,
        max_salinity=data.groupby(['h3'])['Salinity'].max().values,
        temperature=data.groupby(['h3'])['Temperature'].median().values,
        min_temperature=data.groupby(['h3'])['Temperature'].min().values,
        max_temperature=data.groupby(['h3'])['Temperature'].max().values,
        oxygen=data.groupby(['h3'])['Oxygen'].median().values,
        min_oxygen=data.groupby(['h3'])['Oxygen'].min().values,
        max_oxygen=data.groupby(['h3'])['Oxygen'].max().values
    )
    # Feature Layer uses centroid points as geometry
    add_centroid_lat(df2)
    add_centroid_lon(df2)

    df2.to_csv(filepath, header=True, index=False)


def write_out_corals(data, filepath):
    """ prepare data for corals feature layer. WARNING: mutates the provided DataFrame"""

    # drop unneeded columns. assumes 'columns_required_by_corals_layer' is a subset of all columns
    cols_to_drop = set(data.columns.values) - set(columns_required_by_corals_layer)
    data.drop(columns=cols_to_drop, inplace=True)

    # h3_1 column not used but required for backward compatibility with hosted FeatureLayer
    data['h3_1'] = ''
    # rename h3 column to maintain backward compatibility with hosted FeatureLayer
    data.rename(columns={'h3': 'h3_2'}, inplace=True)

    # map categorical values to ints
    substitute_ocean_values(data)
    substitute_fmc_values(data)

    # WARNING: DataFrame has position of h3_1,h3_2 swapped in the output CSV file. *might* cause a problem with the
    # update of Feature Layer
    data.to_csv(filepath, header=True, index=False)


def main(in_filename, output_dir, overwrite=False):
    if not os.path.exists(in_filename):
        logging.error(f'file {in_filename} does not exist')
        return

    os.makedirs(output_dir, exist_ok=True)

    for fn in [hexbin_file_name, corals_file_name, scientific_names_file_name]:
        fp = os.path.join(output_dir, fn)
        if os.path.exists(fp) and not overwrite:
            logging.error(f'file {fp} already exists')
            # TODO better to return from main function or raise Exception?
            return
            # raise Exception(f'file {fp} already exists')
        elif os.path.exists(fp):
            logging.warning(f'overwriting output file {fp}')

    # charset = get_charset(in_filename)
    # programmatically determined charset of 'ascii' fails w/ UnicodeDecodeError but 'cp1252' works
    df = pd.read_csv(in_filename, encoding='cp1252', keep_default_na=False, low_memory=False)

    # remove invalid rows
    df.drop(df[df['Flag'] > 0].index, inplace=True)
    df.drop(df[df['Longitude'] == -999].index, inplace=True)
    df.drop(df[df['Latitude'] == -999].index, inplace=True)

    write_out_scientific_names(data=df, filepath=os.path.join(output_dir, scientific_names_file_name))

    # add H3 index
    add_h3_index(df, 'h3', level=4)

    # remove placeholder values
    df.replace(to_replace='NA', value='', inplace=True)  # removes "NA" in all columns
    df.replace(to_replace={'ObservationYear': -999}, value=np.nan, inplace=True)
    df.replace(to_replace={'DepthInMeters': -999}, value=np.nan, inplace=True)
    df.replace(to_replace={'Salinity': -999}, value=np.nan, inplace=True)
    df.replace(to_replace={'Temperature': -999}, value=np.nan, inplace=True)
    df.replace(to_replace={'Oxygen': -999}, value=np.nan, inplace=True)

    write_out_hexbins(data=df, filepath=os.path.join(output_dir, hexbin_file_name))

    write_out_corals(data=df, filepath=os.path.join(output_dir, corals_file_name))


if __name__ == "__main__":
    levels = {
        'error': logging.ERROR,
        'warning': logging.WARNING,
        'info': logging.INFO,
        'debug': logging.DEBUG
    }

    # setup command line arguments
    arg_parser = argparse.ArgumentParser(
        description="""create files to support Deep-sea Corals Portal"""
    )
    arg_parser.add_argument("--input", required=True, help="path to input file")
    arg_parser.add_argument("--output_dir", default=".", help="directory to hold output files, default is current directory")
    arg_parser.add_argument("--overwrite", action="store_true", help="overwrite existing output files")
    arg_parser.add_argument("--loglevel", default="warning", required=False,
                            choices=['debug', 'info', 'warning', 'error'],
                            help="set verbosity of logging, default is 'warning'")
    args = arg_parser.parse_args()
    logging.basicConfig(level=levels.get(args.loglevel))
    logging.getLogger('chardet').level = logging.ERROR

    # WARNING: these specific filenames are dependencies of other parts of Deep Sea Corals Portal
    hexbin_file_name = "h3_summary.csv"
    corals_file_name = "DSCRTP_NatDB_FeatureLayer.csv"
    scientific_names_file_name = "scientific_names.json"

    columns_required_by_corals_layer = [
        'DatasetID', 'CatalogNumber', 'SampleID', 'ImageURL', 'HighlightImageURL', 'ScientificName',
        'VerbatimScientificName', 'VernacularNameCategory', 'TaxonRank', 'AphiaID', 'Phylum', 'Class', 'Order',
        'Family', 'Genus', 'Synonyms', 'IdentificationQualifier', 'Ocean', 'FishCouncilRegion', 'Locality', 'Latitude',
        'Longitude', 'DepthInMeters', 'ObservationDate', 'ObservationYear', 'SurveyID', 'Vessel', 'PI', 'EventID',
        'SamplingEquipment', 'Temperature', 'Salinity', 'Oxygen', 'DataProvider', 'h3']

    main(in_filename=args.input, output_dir=args.output_dir, overwrite=args.overwrite)
