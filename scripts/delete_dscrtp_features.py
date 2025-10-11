import os
import argparse
import logging
import pandas as pd
from collections import defaultdict
from arcgis.gis import GIS

"""
delete_dscrtp_features.py
Given a raw corals database CSV-format file and file of features to delete, this script
will directly remove the records from the hosted feature layer. No output is produced.    
"""

#
# supporting functions
#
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


def main(args):
    # create connection to NOAA GeoPlatform
    gis = GIS(url='https://noaa.maps.arcgis.com', username=args.username, password=args.password)

    if not os.path.exists(args.complete_database):
        logging.error(f'file {args.complete_database} does not exist')
        return

    if not os.path.exists(args.deletes):
        logging.error(f'file {args.complete_database} does not exist')
        return

    df = load_cleaned_file(args.complete_database)
    deletes_df = load_cleaned_file(args.deletes)

    if args.environment == 'production':
        logging.info(f'using the {args.environment} feature layer')
        item = gis.content.get('aabf6845f3ed47eca8a5a1d538aec7c5')
    else:
        logging.info(f'using the {args.environment} feature layer')
        item = gis.content.get('b44290c71654464da40cc80284f8626a')

    flayer = item.layers[0]
    # get all records from feature layer but only need the CatalogNumber, ObjectId attributes. takes ~3m
    fset = flayer.query(out_fields=['CatalogNumber', 'ObjectId'], return_geometry=False)

    # find the intersection between the CatalogNumbers to be deleted and the existing feature layer records
    matching_records = fset.sdf[fset.sdf['CatalogNumber'].isin(deletes_df['CatalogNumber'])]
    oids_str = ','.join(matching_records['ObjectId'].astype(str))

    if len(deletes_df) == len(matching_records):
        logging.info(f"Number of records to be deleted from {args.environment} feature layer: {len(matching_records)}")
    else:
        raise Exception("list of records does not match")

    if not args.dry_run:
        delete_result = flayer.edit_features(deletes=oids_str)
        if not all([i['success'] for i in delete_result['updateResults']]):
            raise Exception(f"failed to delete all {len(matching_records)} records")


if __name__ == "__main__":
    levels = {
        'error': logging.ERROR,
        'warning': logging.WARNING,
        'info': logging.INFO,
        'debug': logging.DEBUG
    }

    # setup command line arguments
    arg_parser = argparse.ArgumentParser(
        description="""delete records from hosted feature layer"""
    )
    arg_parser.add_argument("--complete_database", required=True, help="path to CSV file of complete database")
    arg_parser.add_argument("--deletes", required=True, help="path to CSV file of CatalogNumbers to delete")
    arg_parser.add_argument("--dry-run", action="store_true", help="report proposed changes but do not update featurelayer")
    arg_parser.add_argument("--environment", default="production", required=False, choices=['production', 'test'], help="which feature layer to use")
    arg_parser.add_argument("--loglevel", default="info", required=False,
                            choices=['debug', 'info', 'warning', 'error'],
                            help="set verbosity of logging, default is 'warning'")
    arg_parser.add_argument("--username", required=False, default="ncei_cds_noaa", help="username for ArcGIS Online")
    arg_parser.add_argument("--password", required=True, help="password for ArcGIS Online")
    args = arg_parser.parse_args()
    logging.basicConfig(level=levels.get(args.loglevel))

    main(args)