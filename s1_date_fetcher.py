import ee
import pandas as pd
from datetime import datetime

# NOTE ON AUTHENTICATION:
# Before running this script, you MUST authenticate Google Earth Engine (GEE)
# by running the following command in your terminal:
# earthengine authenticate
# (This step is complete, as confirmed by 'Credentials already exist.')

# --- Configuration (Based on your automated_labels.ipynb snippet) ---
# Location (Coordinates: Longitude, Latitude)
# This point is near the India/Bangladesh border area.
GEOMETRY_POINT = (92.76, 26.54)
START_DATE = '2020-07-11'
END_DATE = '2023-07-11'
# -----------------------------------------------------------------

# >>>>>> CRITICAL STEP: PROJECT ID INSERTED <<<<<<
# This ID is the one you confirmed is registered for your account.
USER_GEE_PROJECT_ID = 'organic-victory-454315-p7' 

def fetch_s1_dates(geometry_point, start_date, end_date):
    """
    Initializes Earth Engine, filters the Sentinel-1 ImageCollection,
    and extracts all acquisition dates within the defined area and time range.
    """
    try:
        # 1. Initialize Earth Engine using the explicitly provided, registered project ID.
        ee.Initialize(opt_url='https://earthengine-highvolume.googleapis.com', project=USER_GEE_PROJECT_ID)
        print(f"Earth Engine initialized successfully using project: {USER_GEE_PROJECT_ID}.")
    except Exception as e:
        # Provides guidance if authentication or connection fails
        print(f"Error initializing Earth Engine: {e}")
        print("\n--- CRITICAL ERROR ---")
        print("Even with the correct project ID, the initialization failed. This means")
        print("there may be a network or deep authentication issue (e.g., the service")
        print("account needs re-verification). Please check your GEE Code Editor status.")
        print("----------------------")
        return pd.DataFrame() # Return empty DataFrame on failure

    # Define the geometry (Point) and date range
    ee_geometry = ee.Geometry.Point(geometry_point)
    ee_start_date = ee.Date(start_date)
    ee_end_date = ee.Date(end_date)

    # 2. Filter the Sentinel-1 Image Collection
    s1_collection = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterDate(ee_start_date, ee_end_date)
        .filterBounds(ee_geometry)
        # Apply standard flood mapping filtering: IW mode, VV and VH polarization
        .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
        .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
        .filter(ee.Filter.eq('instrumentMode', 'IW'))
    )

    # 3. Function to extract the date property
    def get_date_feature(image):
        """Maps over the ImageCollection to extract the date string."""
        # 'system:time_start' is the Unix timestamp of the image acquisition
        date = ee.Date(image.get('system:time_start')).format().slice(0, 10)
        return ee.Feature(None, {'Date': date})

    # 4. Map the function and get the information from GEE
    print(f"Fetching dates for {geometry_point} between {start_date} and {end_date}...")
    
    # Use toList().getInfo() to retrieve the list of features from the server
    date_features = s1_collection.map(get_date_feature).getInfo().get('features', [])

    # 5. Extract dates into a Pandas DataFrame
    data = [f['properties']['Date'] for f in date_features if 'Date' in f['properties']]
    
    # Remove duplicate dates (a single day may have multiple paths/images)
    unique_dates = sorted(list(set(data))) 

    df = pd.DataFrame(unique_dates, columns=['Date'])
    
    # Format the dates as YYYY-MM-DD
    df['Date'] = pd.to_datetime(df['Date']).dt.strftime('%Y-%m-%d')
    
    return df

if __name__ == "__main__":
    s1_dates_df = fetch_s1_dates(GEOMETRY_POINT, START_DATE, END_DATE)

    if not s1_dates_df.empty:
        print("\n--- Fetched Sentinel-1 Acquisition Dates ---")
        print(f"Found {len(s1_dates_df)} unique dates.")
        print(s1_dates_df.to_markdown(index=False)) # Output in markdown table format
        print("\nData saved to a DataFrame 's1_dates_df'.")
