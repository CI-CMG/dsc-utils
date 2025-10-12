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
Given a raw corals database CSV-format file and (optionally) files for new and modified records, produces up to seven 
output files to support the Deep-sea Corals Portal:
  * scientific_names.json: list of unique values in the ScientificName field
  * all_features.csv: CSV-format data file to update the hosted feature layer of points
  * modified_features.csv: CSV-format data file to update attribures of the existing the hosted feature layer
  * new_features.csv: CSV-format data file to add new features to the hosted feature layer
  * h3_summary.csv: CSV-format data file to update the hosted feature layer of H3 hexbins
  * oceans.csv: CSV-format look-up table mapping the original names to integer codes
  * fish_councils.csv: CSV-format look-up table mapping the original names to integer codes
All output file names can be overridden with command-line parameters. The all_features.csv file is not generally used
unless reloading the entire feature layer.
"""

# columns written to the output file. Includes generated columns
output_columns = [
    'DatasetID', 'CatalogNumber', 'SampleID', 'ImageURL', 'HighlightImageURL', 'ScientificName',
    'VerbatimScientificName', 'VernacularNameCategory', 'TaxonRank', 'AphiaID', 'Phylum', 'Class', 'Order_',
    'Family', 'Genus', 'Synonyms', 'IdentificationQualifier', 'OceanCode', 'FishCouncilRegionCode', 'Locality', 'Latitude',
    'Longitude', 'DepthInMeters', 'ObservationDate', 'ObservationYear', 'SurveyID', 'Vessel', 'PI', 'EventID',
    'SamplingEquipment', 'Temperature', 'Salinity', 'Oxygen', 'DataProvider', 'h3_2', 'h3_1'
]

#
# TODO extract these functions to external module
# supporting functions
#
def get_ocean_lut():
    return {
        'Arctic': 0,
        'Indian': 1,
        'North Atlantic': 2,
        'North Pacific': 3,
        'South Atlantic': 4,
        'South Pacific': 5,
        'Southern': 6
    }


def get_fmc_lut():
    return {
        'Caribbean': 0,
        'Gulf (formerly Gulf of Mexico)': 1,
        'Mid-Atlantic': 2,
        'New England': 3,
        'North Pacific': 4,
        'Pacific': 5,
        'South Atlantic': 6,
        'Unknown': 7,
        'Western Pacific': 8
    }


def calc_h3(row, level=1):
    try:
        return h3.latlng_to_cell(row['Latitude'], row['Longitude'], level)
    except:
        print(f"error calculating H3 on {row['Latitude']}, {row['Longitude']}")


def add_h3_index(df, column_name, level=1):
    df[column_name] = df.apply(lambda row: calc_h3(row, level), axis=1)


def calc_centroid_lat(row):
    # linter warning is incorrect. The function returns a 2-element tuple
    return round(h3.cell_to_latlng(row['h3_2'])[0], 5) # noqa


def calc_centroid_lon(row):
    return round(h3.cell_to_latlng(row['h3_2'])[1], 5) # noqa


def add_centroid_lat(df):
    df['latitude'] = df.apply(lambda row: calc_centroid_lat(row), axis=1)


def add_centroid_lon(df):
    df['longitude'] = df.apply(lambda row: calc_centroid_lon(row), axis=1)


def write_out_scientific_names(data, filepath):
    """given a DataFrame and file path, write all unique values from the ScientificName column"""
    with open(filepath, "w") as outfile:
        outfile.write(json.dumps(sorted(data['ScientificName'].unique())))
        outfile.write("\n")


def write_out_hexbins(data, filepath):
    """given a DataFrame and file path, write out a CSV file with one record per unique H3 value"""

    # create a copy to avoid mutating the DataFrame passed in
    mydata = data.copy()[['Longitude', 'Latitude', 'DepthInMeters', 'Salinity', 'Temperature', 'Oxygen']]

    # add columns for H3 indexes
    add_h3_index(mydata, 'h3_2', level=4)

    # create new DataFrame initialized with counts per hexbin
    h3_df = pd.DataFrame({'counts': mydata['h3_2'].value_counts().sort_index()})

    # convert index values to column
    h3_df.reset_index(inplace=True)
    h3_df.rename(columns={'index': 'h3_2'}, inplace=True)

    h3_df = h3_df.assign(
        min_depth=mydata.groupby(['h3_2'])['DepthInMeters'].min().values,
        max_depth=mydata.groupby(['h3_2'])['DepthInMeters'].max().values,
        salinity=mydata.groupby(['h3_2'])['Salinity'].median().values,
        min_salinity=mydata.groupby(['h3_2'])['Salinity'].min().values,
        max_salinity=mydata.groupby(['h3_2'])['Salinity'].max().values,
        temperature=mydata.groupby(['h3_2'])['Temperature'].median().values,
        min_temperature=mydata.groupby(['h3_2'])['Temperature'].min().values,
        max_temperature=mydata.groupby(['h3_2'])['Temperature'].max().values,
        oxygen=mydata.groupby(['h3_2'])['Oxygen'].median().values,
        min_oxygen=mydata.groupby(['h3_2'])['Oxygen'].min().values,
        max_oxygen=mydata.groupby(['h3_2'])['Oxygen'].max().values
    )

    # Feature Layer uses centroid points as geometry
    add_centroid_lat(h3_df)
    add_centroid_lon(h3_df)

    # rename to match FeatureLayer
    h3_df.rename(columns={'h3_2': 'h3'}, inplace=True)

    # export to file
    h3_df.to_csv(filepath, header=True, index=False)

    return h3_df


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


def check_for_duplicate_catalog_numbers(df):
    counts = df['CatalogNumber'].value_counts()
    duplicates = counts[counts > 1]
    if len(duplicates):
        logging.warning(f"found {len(duplicates)} records with duplicate catalog numbers")
        df.drop_duplicates(inplace=True)


def write_out_corals(data, corals_file):
    """ prepare data for corals feature layer"""
    oceans = get_ocean_lut()
    councils = get_fmc_lut()

    # A bit of a hack to accommodate ArcGIS Online import. For fields other than String type, the first few rows must
    # contain a representative value.
    # find the first row with values for numeric columns
    data_typing_row = get_data_typing_row(data)

    # The following brings the first record containing values in requisite numeric fields to top of DataFrame (and exported CSV file)
    with warnings.catch_warnings():
        # TODO: pandas 2.1+ has a FutureWarning for concatenating DataFrames with Null entries
        warnings.filterwarnings("ignore", category=FutureWarning)
        data = pd.concat([pd.DataFrame([data_typing_row]), data], ignore_index=True)

    # concatenating row cause duplicate CatalogNumber which the feature layer schema doesn't allow
    data.drop_duplicates(inplace=True)

    # replace string columns for Ocean and FishCouncil names with integers
    data['OceanCode'] = data['Ocean'].map(oceans).astype('int8')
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

    if filepath.endswith('.csv'):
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
    elif filepath.endswith('.txt'):
        df = pd.read_table(
            filepath,
            # encoding must be specified when reading excel output?
            encoding='cp1252',
            # na_values supplements built-in list of null value placeholders
            na_values=['-999.0', ' '],
            dtype=dscrtp_dtypes,
            usecols=input_columns,
            # index_col='CatalogNumber',
            low_memory=False)
    else:
        raise ValueError('File extension must be .csv or .txt')

    logging.info(f'Loaded {len(df)} rows from {filepath}')
    return df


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

    if filepath.endswith('.csv'):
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
    elif filepath.endswith('.txt'):
        df = pd.read_table(
            filepath,
            # encoding must be specified when reading excel output?
            encoding='cp1252',
            # na_values supplements built-in list of null value placeholders
            na_values=['-999.0', ' '],
            dtype=dscrtp_dtypes,
            usecols=input_columns,
            # index_col='CatalogNumber',
            low_memory=False)
    else:
        raise ValueError('File extension must be .csv or .txt')

    raw_linecount = len(df)
    # remove invalid rows
    df.drop(df[df['Flag'] > 0].index, inplace=True)
    logging.info(f'removed {raw_linecount - len(df)} rows from {filepath}')
    logging.info(f'Loaded {len(df)} valid rows from {filepath}')
    return df


def write_ocean_values(data, filepath):
    # retrieve hardcoded lookup table for Ocean values and compare to values in current file
    ocean_lut = get_ocean_lut()
    new_ocean_lut = {value: i for i, value in enumerate(np.sort(data['Ocean'].unique()))}
    if not ocean_lut == new_ocean_lut:
        logging.warning(f'ocean names do not match expected values')
    pd.Series(ocean_lut).to_csv(path_or_buf=filepath, index_label='name', header=['value'])


def write_fmc_values(data, filepath):
    # retrieve hardcoded lookup table for Fishery Management Council Regions and compare to values in current file
    data['FishCouncilRegion'] = data['FishCouncilRegion'].fillna('Unknown')  # not all records have FMC values which is a problem
    fmc_lut = get_fmc_lut()
    new_fmc_lut = {value: i for i, value in enumerate(np.sort(data['FishCouncilRegion'].unique()))}
    if not fmc_lut == new_fmc_lut:
        logging.warning(f'FisheryManagementCouncil names do not match expected values')
    pd.Series(fmc_lut).to_csv(path_or_buf=filepath, index_label='name', header=['value'])


def main(args):
    input_filename = args.complete_database
    output_dir = args.output_dir
    hexbin_filename = args.hexbin_filename
    scientific_names_filename = args.scientific_names

    if not os.path.exists(input_filename):
        logging.error(f'file {input_filename} does not exist')
        return

    os.makedirs(output_dir, exist_ok=True)

    # load complete database to generate look up tables and list of unique scientific names
    df = load_cleaned_file(args.complete_database)

    # check ocean values and write out
    write_ocean_values(data=df, filepath=os.path.join(output_dir, args.oceans_lut))

    # check fmc values and write out
    write_fmc_values(data=df, filepath=os.path.join(output_dir, args.fish_councils_lut))

    # to be uploaded to https://www.ncei.noaa.gov/waf/dsc-data/config/DeepSeaCorals/scientific_names.json
    write_out_scientific_names(data=df, filepath=os.path.join(output_dir, scientific_names_filename))

    # TODO replace with direct update of hosted feature layer
    write_out_hexbins(data=df, filepath=os.path.join(output_dir, hexbin_filename))

    # write out complete database in form suitable for updating corals feature layer
    write_out_corals(data=df, corals_file=os.path.join(output_dir, args.all_output))

    if args.adds and os.path.exists(args.adds):
        adds_df = load_cleaned_file(args.adds)
        logging.info(f'preparing {len(adds_df)} new records')
        write_out_corals( data=adds_df, corals_file=os.path.join(output_dir, args.adds_output))
    else:
        logging.warning(f'new features file not provided or does not exist')

    if args.updates and os.path.exists(args.updates):
        updates_df = load_cleaned_file(args.updates)
        logging.info(f'preparing {len(updates_df)} changed records')
        write_out_corals(data=updates_df, corals_file=os.path.join(output_dir, args.updates_output))
    else:
        logging.warning(f'updates features file not provided or does not exist')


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
    arg_parser.add_argument("--all_output", default="all_features.csv", help="output file for all features")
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

    main(args)