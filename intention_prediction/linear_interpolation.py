#!/usr/bin/env python
# coding: utf-8

# In[8]:


# in parts from chat gpt
import shapely
from shapely.geometry import Point, LineString
import numpy as np

def interpolate(point1, point2, num_points):
    # Create a line from the two points
    line = LineString([point1, point2])
    
    # Determine the number of steps based on num_points
    steps = max(1, num_points)  # Ensure we have at least one step
    
    pts = []
    
    # Interpolate points in steps between 0 and 1 (normalized distance)
    for div in np.linspace(0.0, 1.0, steps + 1):  # Including 1.0 to ensure the end point is included
        interpolated_point = line.interpolate(div, normalized=True)
        pts.append(interpolated_point.coords[:][0])  # Add the coordinates of the interpolated point
    
    return pts


# In[9]:


import numpy as np
from filterpy.kalman import KalmanFilter
from filterpy.common import Q_discrete_white_noise
from scipy.spatial.transform import Rotation as R
import pandas as pd
from collections import Counter
import geopy.distance


# In[10]:


# Read in CSV
file_path = 'data/26751032_traces_formatted_for_clustering_no_cutoff_full_data.csv'   
#print(data['speed'])
# Parse the GPS data to ensure it's in list format
def parse_data(column):
    parsed = []
    for entry in column:
        try:
            # Convert each entry into a list of tuples if it's in string format
            value_list = eval(entry) if isinstance(entry, str) else entry
            parsed.append(value_list)
        except:
            parsed.append([])  # Append an empty list if parsing fails
    return parsed

# Load the CSV and parse the data columns
data = pd.read_csv(file_path)
data['GPS data'] = parse_data(data['GPS data'])
data['linear acceleration'] = parse_data(data['linear acceleration'])
data['accuracy'] = parse_data(data['accuracy'])
data['rotation vector'] = parse_data(data['rotation vector'])
data['timestamp'] = parse_data(data['timestamp'])

# Display the first few rows to verify the parsing
print(data['speed'][1])

# From ChatGPT
import pandas as pd
import json  # For handling JSON-like strings

# Function to parse list-like strings
def parse_column_to_list(column):
    parsed = []
    for entry in column:
        if pd.isna(entry):  # Handle NaN or None entries
            parsed.append([])
        elif isinstance(entry, str):
            try:
                # Preprocess: Replace `None` with `null` for JSON compatibility
                entry = entry.replace("None", "null").replace("nan", "null")
                
                # Parse the string as a JSON array
                value_list = json.loads(entry)
                
                if isinstance(value_list, list):
                    parsed.append(value_list)
                else:
                    parsed.append([])  # Fallback for non-list results
            except Exception as e:
                print(f"Error parsing entry: {entry}\nException: {e}")
                parsed.append([])  # Fallback for unparseable strings
        else:
            parsed.append([])  # Fallback for unexpected data types
    return parsed

data['speed'] = parse_column_to_list(data['speed'])


# In[11]:


gps_interpolated = []

# For each trace in the data
for index, line in data.iterrows():
    gps_points = line['GPS data']
    timestamps = line['timestamp']
    
    new_data = []
    old_point = None
    num_nones = 0

    for i in range(len(gps_points)):
        if gps_points[i][0] is not None:  # Valid GPS point
            curr_point = Point(gps_points[i][0], gps_points[i][1])
            
            if old_point is not None and num_nones > 0:  # Interpolation needed
                # Interpolate between old_point and curr_point
                points = interpolate(old_point, curr_point, num_nones)
                new_data.extend(points)
            
            # Append current point and reset counters
            #new_data.append(curr_point.coords[:][0])
            old_point = curr_point
            num_nones = 0
        else:
            num_nones += 1  # Count consecutive None values
    new_data.append((old_point.x, old_point.y))
    # Handle trailing None values (if needed)
    if num_nones > 0 and old_point is not None:
        # Pad trailing Nones with last valid GPS point
        new_data.extend([old_point.coords[:][0]] * num_nones)

    # Save new data
    gps_interpolated.append(new_data)

# Replace original GPS data with the interpolated version
data['GPS data'] = gps_interpolated   


# In[12]:


print(data.head())


# In[13]:


# save data as CSV
data.to_csv('26751032_full_linear_interpolated_new.csv', sep=',', index=False, encoding='utf-8')


# In[ ]:





# In[ ]:





# In[ ]:




