import os
import argparse
import logging
import pandas as pd
from collections import defaultdict
from arcgis.gis import GIS
import h3

"""
update_dscrtp_hexbins.py
Given a raw corals database CSV-format file, this script
will directly update the hexbin features in the hosted feature layer. No output is produced and existing
feature attributes are just updated - no features are added or removed.  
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


def write_out_hexbins(data):
    # add columns for H3 indexes
    add_h3_index(data, 'h3', level=4)

    # create new DataFrame initialized with counts per hexbin
    h3_df = pd.DataFrame({'counts': data['h3'].value_counts().sort_index()})
    # convert index values to column
    h3_df.reset_index(inplace=True)
    h3_df.rename(columns={'index': 'h3'}, inplace=True)

    h3_df = h3_df.assign(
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
    add_centroid_lat(h3_df)
    add_centroid_lon(h3_df)

    return h3_df

#
# end shared functions
#

def main(args):
    # create connection to NOAA GeoPlatform
    gis = GIS(url='https://noaa.maps.arcgis.com', username=args.username, password=args.password)

    if not os.path.exists(args.complete_database):
        logging.error(f'file {args.complete_database} does not exist')
        return

    df = load_cleaned_file(args.complete_database)

    if args.environment == 'production':
        logging.info(f'using the {args.environment} feature layer')
        item = gis.content.get('206fce0aef034b17baea870f93e9815c')
    else:
        raise Exception(f'unsupported environment: {args.environment}')
        # logging.info(f'using the {args.environment} feature layer')
        # item = gis.content.get('b44290c71654464da40cc80284f8626a')

    flayer = item.layers[0]
    # get all records from feature layer
    fset = flayer.query(return_geometry=False)

    h3_df = write_out_hexbins(df)
    # find the intersection between the CatalogNumbers to be deleted and the existing feature layer records
    # matching_records = fset.sdf[fset.sdf['CatalogNumber'].isin(deletes_df['CatalogNumber'])]
    # oids_str = ','.join(matching_records['ObjectId'].astype(str))


    if not args.dry_run:
        pass
        # delete_result = flayer.edit_features(deletes=oids_str)
        # if not all([i['success'] for i in delete_result['updateResults']]):
        #     raise Exception(f"failed to delete all {len(matching_records)} records")


if __name__ == "__main__":
    levels = {
        'error': logging.ERROR,
        'warning': logging.WARNING,
        'info': logging.INFO,
        'debug': logging.DEBUG
    }

    # setup command line arguments
    arg_parser = argparse.ArgumentParser(
        description="""update the DSCRTP hexbin feature layer"""
    )
    arg_parser.add_argument("--complete_database", required=True, help="path to CSV file of complete database")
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