import pandas as pd
import numpy as np
from collections import defaultdict
import h3
import warnings
import logging
import os
import argparse
import json
# import chardet


"""
update_dsc_portal.py
Given a raw corals database CSV-format file, produces 3 output files to support the Deep-sea Corals Portal:
  * scientific_names.json: list of unique values in the ScientificName field
  * DSCRTP_NatDB_FeatureLayer.csv: CSV-format data file to update the hosted feature layer of points
  * h3_summary.csv: CSV-format data file to update the hosted feature layer of H3 hexbins    
"""

# columns written to the output file. Includes generated columns
output_columns = [
    'DatasetID', 'CatalogNumber', 'SampleID', 'ImageURL', 'HighlightImageURL', 'ScientificName',
    'VerbatimScientificName', 'VernacularNameCategory', 'TaxonRank', 'AphiaID', 'Phylum', 'Class', 'Order_',
    'Family', 'Genus', 'Synonyms', 'IdentificationQualifier', 'OceanCode', 'FishCouncilRegionCode', 'Locality', 'Latitude',
    'Longitude', 'DepthInMeters', 'ObservationDate', 'ObservationYear', 'SurveyID', 'Vessel', 'PI', 'EventID',
    'SamplingEquipment', 'Temperature', 'Salinity', 'Oxygen', 'DataProvider', 'h3_2', 'h3_1'
]


# supporting functions
def calc_h3(row, level=1):
    try:
        return h3.latlng_to_cell(row['Latitude'], row['Longitude'], level)
    except:
        print(f"error calculating H3 on {row['Latitude']}, {row['Longitude']}")


def add_h3_index(df, column_name, level=1):
    df[column_name] = df.apply(lambda row: calc_h3(row, level), axis=1)


def calc_centroid_lat(row):
    # linter warning is incorrect. The function returns a 2-element tuple
    return round(h3.cell_to_latlng(row['h3_2'])[0], 5)


def calc_centroid_lon(row):
    return round(h3.cell_to_latlng(row['h3_2'])[1], 5)


def add_centroid_lat(df):
    df['latitude'] = df.apply(lambda row: calc_centroid_lat(row), axis=1)


def add_centroid_lon(df):
    df['longitude'] = df.apply(lambda row: calc_centroid_lon(row), axis=1)


def write_out_scientific_names(data, filepath):
    """given a DataFrame and file path, write all unique values from the ScientificName column"""
    with open(filepath, "w") as outfile:
        outfile.write(json.dumps(sorted(data['ScientificName'].unique())))


def write_out_hexbins(data, filepath):
    """given a DataFrame and file path, write out a CSV file with one record per unique H3 value"""

    # add columns for H3 indexes
    add_h3_index(data, 'h3_2', level=4)

    # create new DataFrame initialized with counts per hexbin
    h3_df = pd.DataFrame({'counts': data['h3_2'].value_counts().sort_index()})
    # convert index values to column
    h3_df.reset_index(inplace=True)
    h3_df.rename(columns={'index': 'h3_2'}, inplace=True)

    h3_df = h3_df.assign(
        min_depth=data.groupby(['h3_2'])['DepthInMeters'].min().values,
        max_depth=data.groupby(['h3_2'])['DepthInMeters'].max().values,
        salinity=data.groupby(['h3_2'])['Salinity'].median().values,
        min_salinity=data.groupby(['h3_2'])['Salinity'].min().values,
        max_salinity=data.groupby(['h3_2'])['Salinity'].max().values,
        temperature=data.groupby(['h3_2'])['Temperature'].median().values,
        min_temperature=data.groupby(['h3_2'])['Temperature'].min().values,
        max_temperature=data.groupby(['h3_2'])['Temperature'].max().values,
        oxygen=data.groupby(['h3_2'])['Oxygen'].median().values,
        min_oxygen=data.groupby(['h3_2'])['Oxygen'].min().values,
        max_oxygen=data.groupby(['h3_2'])['Oxygen'].max().values
    )
    # Feature Layer uses centroid points as geometry
    add_centroid_lat(h3_df)
    add_centroid_lon(h3_df)

    h3_df.to_csv(filepath, header=True, index=False)


def get_data_typing_row(df):
    # try to find a row with all the optional numeric columns populated
    rows = df[
        df['Temperature'].notnull() &
        df['Salinity'].notnull() &
        df['Oxygen'].notnull() &
        df['AphiaID'].notnull() &
        df['DepthInMeters'].notnull() &
        df['ObservationYear'].notnull()
    ]

    if len(rows) > 0:
        logging.info(f"CatalogNumber {rows.iloc[0]['CatalogNumber']} being used for data typing...")
        return rows.iloc[0]
    else:
        logging.info("using default row for data typing...")
        return pd.Series({
            'DatasetID': 'NOAA_AFSC_Bottom_Trawl_Survey',
            'CatalogNumber': 101286,
            'SampleID': 'CAS 185926',
            'ImageURL': None,
            'HighlightImageURL': None,
            'ScientificName': 'Anthomastus',
            'VerbatimScientificName': None,
            'VernacularNameCategory': 'gorgonian coral',
            'TaxonRank': 'genus',
            'AphiaID': 125285,
            'Phylum': 'Cnidaria',
            'Class': 'Octocorallia',
            'Order': 'Scleralcyonacea',
            'Family': 'Coralliidae',
            'Genus': 'Anthomastus',
            'Synonyms': 'Anthomastus (Anthomastus)',
            'IdentificationQualifier': 'morphological ID by taxonomic expert',
            'OceanCode': 3,
            'FishCouncilRegionCode': 5,
            'Locality': 'off Oregon coast',
            'Latitude': 43.2799,
            'Longitude': -125.12943,
            'DepthInMeters': 1206,
            'ObservationDate': '1996-11-15',
            'ObservationYear': 1996,
            'SurveyID': 199615,
            'Vessel': 'Miller Freeman R/V',
            'PI': None,
            'EventID': '200',
            'SamplingEquipment': 'trawl',
            'Temperature': 3.40,
            'Salinity': 34.60,
            'Oxygen': 0.80,
             'DataProvider': 'NOAA, Alaska Fisheries Science Center',
            'h3_2': '8428191ffffffff',
            'h3_1': None
        })


def write_out_corals(data, corals_file, oceans, councils):
    """ prepare data for corals feature layer"""
    # A bit of a hack to accommodate ArcGIS Online import. For fields other than String type, the first few rows must
    # contain a representative value.

    # find the first row with values for numeric columns
    data_typing_row = get_data_typing_row(data)

    # The following brings the first record containing values in requisite numeric fields to top of DataFrame (and exported CSV file)
    with warnings.catch_warnings():
        # TODO: pandas 2.1+ has a FutureWarning for concatenating DataFrames with Null entries
        warnings.filterwarnings("ignore", category=FutureWarning)
        data = pd.concat([pd.DataFrame([data_typing_row]), data], ignore_index=True)

    # ArcGIS doesn't allow duplicate CatalogNumber
    data.drop_duplicates(inplace=True)

    # replace string columns for Ocean and FishCouncil names with integers
    data['OceanCode'] = data['Ocean'].map(oceans).astype('int8')
    # data['FishCouncilRegion'].fillna('Unknown', inplace=True)
    data['FishCouncilRegion'] = data['FishCouncilRegion'].fillna('Unknown')  # not all records have FMC values which is a problem

    data['FishCouncilRegionCode'] = data['FishCouncilRegion'].map(councils).astype('int8')

    # rename to match FeatureLayer. Accommodate reserved word "Order"
    data.rename(columns={'Order': 'Order_'}, inplace=True)

    # add columns for H3 indexes
    add_h3_index(data, 'h3_2', level=4)
    # placeholder for future higher resolution h3 index
    data['h3_1'] = ''

    # write out main DataFrame to disk
    data.to_csv(corals_file, columns=output_columns, header=True, index=False)


# def get_charset(filename):
#     with open(filename, 'rb') as rawdata:
#         result = chardet.detect(rawdata.read(100000))
#     return result['encoding']


def load_cleaned_file(filepath):
    dscrtp_dtypes = defaultdict(lambda: 'string', {
        'CatalogNumber': 'int32',
        'AphiaID': 'Int32',
        'Latitude': 'float32',
        'Longitude': 'float32',
        'DepthInMeters': 'Int16',
        'ObservationYear': 'Int16',
        'Temperature': 'Float32',
        'Salinity': 'Float32',
        'Oxygen': 'Float32'
    })

    # columns read in from input file
    input_columns = [
        'DatasetID', 'CatalogNumber', 'SampleID', 'ImageURL', 'HighlightImageURL', 'ScientificName',
        'VerbatimScientificName', 'VernacularNameCategory', 'TaxonRank', 'AphiaID', 'Phylum', 'Class', 'Order',
        'Family', 'Genus', 'Synonyms', 'IdentificationQualifier', 'Ocean', 'FishCouncilRegion', 'Locality', 'Latitude',
        'Longitude', 'DepthInMeters', 'ObservationDate', 'ObservationYear', 'SurveyID', 'Vessel', 'PI', 'EventID',
        'SamplingEquipment', 'Temperature', 'Salinity', 'Oxygen', 'DataProvider']

    # programmatically determined charset of 'ascii' fails w/ UnicodeDecodeError but 'cp1252' works
    # charset = get_charset(in_filename)

    # see https://pandas.pydata.org/pandas-docs/dev/reference/api/pandas.read_csv.html
    df = pd.read_csv(
        filepath,
        # encoding must be specified when reading excel output?
        encoding='cp1252',
        # na_values supplements built-in list of null value placeholders
        na_values=['-999.0', ' '],
        dtype=dscrtp_dtypes,
        usecols=input_columns,
        # index_col='CatalogNumber',
        low_memory=False)

    logging.info(f'Loaded {len(df)} rows from {filepath}')
    return df

def write_adds_file():
    pass

def write_updates_file():
    pass

def load_uncleaned_file(filepath):
    dscrtp_dtypes = defaultdict(lambda: 'string', {
        'Flag': 'Int16',
        'CatalogNumber': 'int32',
        'AphiaID': 'Int32',
        'Latitude': 'float32',
        'Longitude': 'float32',
        'DepthInMeters': 'Int16',
        'ObservationYear': 'Int16',
        'Temperature': 'Float32',
        'Salinity': 'Float32',
        'Oxygen': 'Float32'
    })

    # columns read in from input file
    input_columns = [
        'Flag', 'DatasetID', 'CatalogNumber', 'SampleID', 'ImageURL', 'HighlightImageURL', 'ScientificName',
        'VerbatimScientificName', 'VernacularNameCategory', 'TaxonRank', 'AphiaID', 'Phylum', 'Class', 'Order',
        'Family', 'Genus', 'Synonyms', 'IdentificationQualifier', 'Ocean', 'FishCouncilRegion', 'Locality', 'Latitude',
        'Longitude', 'DepthInMeters', 'ObservationDate', 'ObservationYear', 'SurveyID', 'Vessel', 'PI', 'EventID',
        'SamplingEquipment', 'Temperature', 'Salinity', 'Oxygen', 'DataProvider']

    df = pd.read_csv(
        filepath,
        encoding='cp1252',
        na_values=['-999.0', ' '],
        dtype=dscrtp_dtypes,
        usecols=input_columns,
        # index_col='CatalogNumber',
        low_memory=False)
    raw_linecount = len(df)
    # remove invalid rows
    df.drop(df[df['Flag'] > 0].index, inplace=True)
    logging.info(f'removed {raw_linecount - len(df)} rows from {filepath}')
    logging.info(f'Loaded {len(df)} valid rows from {filepath}')
    return df


# def main(in_filename, output_dir):
def main(args):
    input_filename = args.complete_database
    output_dir=args.output_dir
    hexbin_filename = args.hexbin_filename
    scientific_names_filename = args.scientific_names

    if not os.path.exists(input_filename):
        logging.error(f'file {input_filename} does not exist')
        return

    os.makedirs(output_dir, exist_ok=True)

    # load complete database to generate look up tables and list of unique scientific names
    df = load_cleaned_file(args.complete_database)

    # create and write out lookup table for Ocean values
    ocean_lut = {value: i for i, value in enumerate(np.sort(df['Ocean'].unique()))}
    output_filename = str(os.path.join(output_dir, args.oceans_lut))
    pd.Series(ocean_lut).to_csv(path_or_buf=output_filename, index_label='name', header=['value'])

    # create and write out lookup table for Fishery Management Council Regions
    # df['FishCouncilRegion'].fillna('Unknown', inplace=True)  # not all records have FMC values which is a problem
    df['FishCouncilRegion'] = df['FishCouncilRegion'].fillna('Unknown')  # not all records have FMC values which is a problem
    output_filename = str(os.path.join(output_dir, args.fish_councils_lut))
    fmc_lut = {value: i for i, value in enumerate(np.sort(df['FishCouncilRegion'].unique()))}
    pd.Series(fmc_lut).to_csv(output_filename, index_label='name', header=['value'])

    # to be uploaded to https://www.ncei.noaa.gov/waf/dsc-data/config/DeepSeaCorals/scientific_names.json
    write_out_scientific_names(data=df, filepath=os.path.join(output_dir, scientific_names_filename))

    # TODO replace with direct update of hosted feature layer
    write_out_hexbins(data=df, filepath=os.path.join(output_dir, hexbin_filename))

    if args.adds and os.path.exists(args.adds):
        # in future updates, only cleaned files will be provided
        # adds_df = load_cleaned_file(args.adds)
        adds_df = load_uncleaned_file(args.adds)

        # WARNING: mutates the provided DataFrame
        write_out_corals(
            data=adds_df,
            corals_file=os.path.join(output_dir, args.adds_output),
            oceans=ocean_lut,
            councils=fmc_lut
        )
    else:
        logging.info(f'new features file not provided or does not exist')

    if args.updates and os.path.exists(args.updates):
        # updates_df = load_cleaned_file(args.updates)
        updates_df = load_uncleaned_file(args.updates)

        # WARNING: mutates the provided DataFrame
        write_out_corals(
            data=updates_df,
            corals_file=os.path.join(output_dir, args.updates_output),
            oceans=ocean_lut,
            councils=fmc_lut
        )
    else:
        logging.info(f'new features file not provided or does not exist')

    if args.deletes and os.path.exists(args.deletes):
        # TODO handles deletes via ArcGIS Python API
        pass
    else:
        logging.info(f'deletes file not provided or does not exist')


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
    arg_parser.add_argument("--complete_database", required=True, help="path to CSV file of complete database")
    arg_parser.add_argument("--adds", help="path to CSV file of new records")
    arg_parser.add_argument("--updates", help="path to CSV file of modified records")
    arg_parser.add_argument("--deletes", help="path to CSV file of CatalogNumbers to delete")
    arg_parser.add_argument("--updates_output", default="modified_features.csv", help="output file for modified features")
    arg_parser.add_argument("--adds_output", default="new_features.csv", help="output file new features")
    arg_parser.add_argument("--output_dir", default=".", help="directory to hold output files, default is current directory")
    arg_parser.add_argument("--fish_councils_lut", default="fish_councils.csv", help="lookup table for fish council regions")
    arg_parser.add_argument("--oceans_lut", default="oceans.csv", help="lookup table for ocean names")
    arg_parser.add_argument("--hexbin_filename", default="h3_summary.csv", help="summary of variables per hexbin")
    arg_parser.add_argument("--scientific_names", default="scientific_names.json", help="list of unique scientific names")
    arg_parser.add_argument("--loglevel", default="warning", required=False,
                            choices=['debug', 'info', 'warning', 'error'],
                            help="set verbosity of logging, default is 'warning'")
    args = arg_parser.parse_args()
    logging.basicConfig(level=levels.get(args.loglevel))
    logging.getLogger('chardet').level = logging.ERROR

    # main(in_filename=args.input, output_dir=args.output_dir, overwrite=args.overwrite)
    main(args)