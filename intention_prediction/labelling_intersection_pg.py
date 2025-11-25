#!/usr/bin/env python
# coding: utf-8

# ### Labelling
# - copeied from project group
# - label uninterpolated traces for better results, otherwise points to clos

# In[1]:


import csv
import math
import pandas as pd
from geopy.distance import great_circle
from collections import defaultdict


# In[26]:


# read in (interpoalted) data
file_path = 'data/26751032_full_linear_interpolated_new.csv'
data = pd.read_csv(file_path)
#print(data.head())

# read in data
file_path = 'data/26751032_traces_formatted_for_clustering_no_cutoff_full_data.csv'
data2 = pd.read_csv(file_path)
#print(data2.head())


# In[27]:


#From ChatGPT

# Parse the GPS data to ensure it's in list format (CHat GPT)
def parse_gps_data(gps_column):
    gps_parsed = []
    for entry in gps_column:
        try:
            # Convert each entry into a list of tuples if it's in string format
            gps_list = eval(entry) if isinstance(entry, str) else entry
            gps_parsed.append(gps_list)
        except:
            gps_parsed.append([])  # Append an empty list if parsing fails
    return gps_parsed

# Load the CSV and parse the GPS data column
data2['GPS data'] = parse_gps_data(data2['GPS data'])
data['GPS data'] = parse_gps_data(data['GPS data'])
data['timestamp'] = parse_gps_data(data['timestamp'])


# In[28]:


# filter out nones
def filterNones(gps_traces):
    new_data = []
    for trace in gps_traces:
        points = []
        for point in trace:
            if point[0] is not None:
                points.append(point)
        print(points)
        new_data.append(points)
    return new_data

data2['GPS data'] = filterNones(data2['GPS data'])


# In[29]:


data2['GPS data'] = parse_gps_data(data2['GPS data'])


# In[30]:


def calculate_bearing(pointA, pointB):
    """Calculate the bearing between two latitude/longitude points."""
    lat1, lon1 = math.radians(pointA[0]), math.radians(pointA[1])
    lat2, lon2 = math.radians(pointB[0]), math.radians(pointB[1])

    dLon = lon2 - lon1
    x = math.sin(dLon) * math.cos(lat2)
    y = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dLon)
    initial_bearing = math.degrees(math.atan2(x, y))
    return (initial_bearing + 360) % 360

def determine_turn_direction(trace):
    """
    Determine turn direction (Right, Left, or Straight) based on start and end bearings.
    Returns 'Unknown' for insufficient trace points.
    """
    if len(trace) < 2:
        return "Unknown"

    #trace.sort(key=lambda x: int(x[schema['timestamp']]))  
    # TODO Sort by timestamp
    
    # get first two and last two trace points
    try:
        pointA = trace[0]
        pointB = trace[1]
        pointC = trace[-2]
        pointD = trace[-1]
        bearing_start = calculate_bearing(pointA, pointB)
        bearing_end = calculate_bearing(pointC, pointD)

        turn_angle = (bearing_end - bearing_start + 360) % 360

        if 45 < turn_angle < 135:
            return "Right"
        elif 225 < turn_angle < 315:
            return "Left"
        else:
            return "Straight"
    except ValueError:
        return "Invalid"

def detect_header(file_path):
    """
    Detect if the CSV file has a header.
    Returns True if the first row contains headers, False otherwise.
    """
    with open(file_path, 'r') as file:
        first_line = file.readline()
        first_row = first_line.strip().split(',')
        try:
            float(first_row[4])  # Check if latitude (or other numeric field) is a number
            float(first_row[5])  # Check if longitude is a number
            return False
        except ValueError:
            return True

def label_traces(input_file, output_file):
    """
    Label each trace segment with turn direction and write to a new CSV file.
    """

    try:
        with open(output_file, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(fieldnames)  # Write headers to the output file
            """
            with open(input_file, 'r') as file:
                reader = csv.reader(file)
                if has_header:
                    next(reader)  # Skip header line

                traces = defaultdict(list)
                for row in reader:
                    traces[row[schema_without_headers['part']]].append(row)

                schema = schema_with_headers if has_header else schema_without_headers

                for part, trace in traces.items():
                    turn_direction = determine_turn_direction(trace, schema)
                    for row in trace:
                        row.append(turn_direction)
                        writer.writerow(row)
            """
        print(f"Labeled traces written to {output_file}")
    except FileNotFoundError:
        print(f"Error: File {input_file} not found.")
    except KeyError as e:
        print(f"Missing expected column: {e}")
    except Exception as e:
        print(f"An error occurred: {e}")

# File paths
#input_file = '../formatted_trace_csvs/test_intersection_full_linear_interpolated_new.csv'
#output_file = '../formatted_trace_csvs/labelled_test_intersection_full_linear_interpolated_new.csv'

# Label traces
#label_traces(input_file, output_file)


# In[31]:


labels = []

for i,trace in enumerate(data2['GPS data']):
    turn_direction = determine_turn_direction(trace)
    labels.append(turn_direction)

#print(labels)
print(len(labels))


# ### Manual fixes for 26751032
# - index 634: marked as right, but straight
# - index 648: marked as right, but straight
# - index 636, 666, 680, 682, 684: start directly in intersection, drop?
# - 683: strange way, drop
# - center = [52.5430795, 13.3764063]

# In[32]:


data['Labels manual'] = labels
data.loc[634, 'Labels manual'] = 'Straight'
data.loc[648, 'Labels manual'] = 'Straight'
data.loc[643, 'Labels manual'] = 'Right'


# In[33]:


# get ids for drops
ids = []
ids.append(data.loc[636]['id'])
ids.append(data.loc[666]['id'])
ids.append(data.loc[680]['id'])
ids.append(data.loc[682]['id'])
ids.append(data.loc[684]['id'])
#print(ids)
for i in range(0,len(ids)):
    data.drop(data.loc[data['id']==ids[i]].index, inplace=True)
    


# In[34]:


# found later, dropped manually
data.drop(591)
data.drop(611)
data.drop(612)


# In[35]:


#print(data.head())


# In[36]:


# save data as CSV
#data.to_csv('labelled_26751032_full_linear_interpolated_new.csv', sep=',', index=False, encoding='utf-8')


# ### Statistics

# In[37]:


# visualize
import folium
import json


def drawPoint(map,point, type):
    if type == 'Right':
        color = "blue"
    elif type == 'Straight':
        color = "red"
    elif type == 'Left':
        color = "green"
    elif type == 'Invalid':
        color = "yellow"
    # mark end to get direction
    folium.CircleMarker(point,
                        radius=7,
                        fill_color=color, # divvy color
                    ).add_to(map)
    
# visualize trace in color depending on cluster
def visualizeTrace(traceData, map, type, num ):
    points = []
   
    for point in traceData:
        if point[0] is not None:
            points.append(point)     
    # mark start
    folium.CircleMarker(
        location=points[0],
        radius=7,
        fill=True,
        fill_color="red",
        color="red",
        #popup=folium.Popup("This is a popup!", parse_html=True),
        tooltip=num
    ).add_to(map)
    # mark end to get direction
    drawPoint(map, points[-1], 'Left')
   
    if type == 'Straight':  
        folium.PolyLine(points, color="red", weight=2.5, opacity=1).add_to(map)
    elif type == 'Left':
        folium.PolyLine(points, color="green", weight=2.5, opacity=1).add_to(map)
    elif type == 'Right':
        folium.PolyLine(points, color="blue", weight=2.5, opacity=1).add_to(map)
    elif type == 'Invalid':
        folium.PolyLine(points, color="yellow", weight=2.5, opacity=1).add_to(map)

# visualize intersections with color marked traces
def visualizeIntersectionSimple(color_pandas,intersectionID):
    
    center = [52.5430795, 13.3764063]

    berlinmap = folium.Map([center[0], center[1]], zoom_start=20, tiles="cartodbpositron")

    for i, trace in enumerate(color_pandas['GPS data']):
        # only very 10th trace is visualized
        if i in color_pandas.index :
            #print(trace)
            ctype = color_pandas['Labels manual'][i]
            #if ctype == 'Left':
                #print(color_pandas['id'][i])
            visualizeTrace(trace, berlinmap, ctype,i)

    folium.map.LayerControl("topright", collapsed=False).add_to(berlinmap)
    name = "All traces for intersection "+intersectionID+".html"
    berlinmap.save(name)
    return berlinmap
    
intersectionID = '[26751032]'
visualizeIntersectionSimple(data,intersectionID)


# In[22]:


file_path = 'data/labelled_26751032_full_linear_interpolated_new.csv'
data = pd.read_csv(file_path)
#print(data.head())


# In[16]:


# how many traces straight, left, right, percentage
total = len (data)
print("Total Number of Traces:", total)
count_left = data['Labels manual'].value_counts().get('Left', 0)
print("Occurrences of Turning 'Left':", count_left)
count_right = data['Labels manual'].value_counts().get('Right', 0)
print("Occurrences of Turning 'Right':", count_right)
count_straight = data['Labels manual'].value_counts().get('Straight', 0)
print("Occurrences of Turning 'Straight':", count_straight)
print("Percantage of Left, Right, Straight:", (count_left/total),(count_right/total),
      (count_straight/total))

