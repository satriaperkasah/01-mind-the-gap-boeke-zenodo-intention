#!/usr/bin/env python
# coding: utf-8

# ### Intention Prediction
# 

# #### Suitable Intersections
# 
# - Original intersection: 26751032, 719 -> 685,['52.5430795', '13.3764063']
#    - Total Number of Traces: 680
#    - Occurrences of Turning 'Left': 58
#    - Occurrences of Turning 'Right': 165
#    - Occurrences of Turning 'Straight': 457
#    - Percantage of Left, Right, Straight: 0.08529411764705883 0.2426470588235294 0.6720588235294118
# 
# 

# In[1]:


import numpy as np
import pandas as pd
import tensorflow as tf
from keras import Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Bidirectional, Dense, Dropout, Masking
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.models import load_model
from sklearn.metrics import precision_score, accuracy_score, f1_score, recall_score
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import geopy.distance
import statistics


# In[2]:


import matplotlib.pyplot as plt
import matplotlib as mpl

mpl.rcParams['text.usetex'] = True
mpl.rcParams['text.latex.preamble'] = r'\usepackage{lmodern}'  # Ensure Type 1 fonts


# In[4]:


# ChatGPT
def stack_features(row, features_column):
    # Stack all feature lists along a new axis to create (time_steps, features)
    arrays = [np.array(row[feature]) for feature in features_column]
    shapes = [arr.shape for arr in arrays]
    if len(set(shapes)) != 1:
        raise ValueError(f"Inconsistent shapes {shapes} in row:\n{row}")
    return np.stack(arrays, axis=-1)


# In[5]:


intersection_numbers  = [
                26751032,
]


# In[6]:


centers = [
    [52.5430795, 13.3764063],
]


# In[19]:


# Chat GPT helped fixing errors
def prepInput(features_column):

   
    data = pd.DataFrame()
    # my code: for all intersections in intersection_numbers: 
    # read in pdf and concatenate
    for i, num in enumerate(intersection_numbers):
        file_path = 'data/flattened_labelled_'+str(num)+'_intersection_full_linear_interpolated.csv'

        # Load the dataset
        data_new = pd.read_csv(file_path)
       
        data = pd.concat([data, data_new], ignore_index=True)


    mask_column = "mask"
    label_column = "Labels manual"

    # Convert string representation of lists into actual list
    for col in features_column + [mask_column, label_column]:
        data[col] = data[col].apply(eval)

    # Combine all features into a single array for easier processing
    data["combined_features"] = data.apply(lambda row: stack_features(row, features_column), axis=1)

    # Extract combined features, masks, and labels
    features = data["combined_features"].to_list()
    masks = data[mask_column].to_list()
    labels = data[label_column].to_list()
    
    # Check dimensions
    print(len(features), features[0].shape, len(masks), len(labels))
    return features,masks,labels


# In[20]:


#apply sliding window of size 3
def sliding_window(data_list, mask_list, label, window_size, step_size=1):
    windows, masks, labels = [], [], []
    
    for i, value in enumerate(data_list):
        if i<len(data_list)-window_size:
            # form new window
            window = (value, data_list[i+1], data_list[i+2])
            windows.append(window)
            # form new mask
            mask = (mask_list[i], mask_list[i+1], mask_list[i+2])
            masks.append(mask)
            labels.append((label,label,label,label,label))
    
    return windows, masks,labels


# ##### Stratified test-split

# In[21]:


data = pd.DataFrame()
len_list = []
# my code: for all intersections in intersection_numbers: 
# read in pdf and concatenate
for i, num in enumerate(intersection_numbers):
    file_path = 'data/flattened_labelled_'+str(num)+'_intersection_full_linear_interpolated.csv'

    # Load the dataset
    data_new = pd.read_csv(file_path)
    len_list.append(len(data_new))
    data = pd.concat([data, data_new], ignore_index=True)

features_column = ['gps lat', 'gps lon', 'speed', 'accuracy', 
                'linear acc. x', 'linear acc. y', 'linear acc. z',
                'rot. vector x', 'rot. vector y', 'rot. vector z', 'rot. vector c']
mask_column = "mask"
label_column = "Labels manual"
# Convert string representation of lists into actual list
for col in features_column + [mask_column, label_column]:
    data[col] = data[col].apply(eval)                
# prepare table for stratified test split
trace_ids = data.index 
y_labels = data['Labels manual'].to_list()
train_ids, test_ids = train_test_split(trace_ids, test_size=0.3, stratify=y_labels, random_state=42)


# In[22]:


result = test_ids.sort_values()
test_ids = result


# In[23]:


# overview on distribution in train/test
left_test = 0
right_test = 0
straight_test = 0
left_train = 0
right_train = 0
straight_train = 0
for id,value in enumerate(test_ids):
    if y_labels[value] == [1,0,0]:
        left_test += 1
    if y_labels[value] == [0,1,0]:
        right_test += 1
    if y_labels[value] == [0,0,1]:
        straight_test += 1
        
for id,value in enumerate(train_ids):
    if y_labels[value] == [1,0,0]:
        left_train += 1
    if y_labels[value] == [0,1,0]:
        right_train += 1
    if y_labels[value] == [0,0,1]:
        straight_train += 1
        
print("Test distribution for left,right,straight: ", left_test, right_test, straight_test)
print("Train distribution for left,right,straight: ", left_train, right_train, straight_train)


# In[24]:


# Calculate class weights for imbalanced data
y_train = []
for i in train_ids:
    y_train.append(y_labels[i])
    
# CHAT GPT
class_weights = compute_class_weight('balanced', classes=np.unique(
                                     np.argmax(y_train, axis=1)),
                                     y=np.argmax(y_train, axis=1))

class_weights = dict(enumerate(class_weights))
print(class_weights)


# ### Build Windows

# In[25]:


# Filter windows by trace IDs
def buildWindows(features_column, window_size):
    step_size = 1
    #train
    train_data_windows = []
    train_data_masks = []
    train_data_labels = []
    features, masks, labels = prepInput(features_column)
    for i in train_ids:
        feature_windows, mask_windows, label_windows= sliding_window(
            features[i], masks[i], y_labels[i], window_size=window_size, step_size=step_size)
        train_data_windows.append(feature_windows)
        train_data_masks.append(mask_windows)
        train_data_labels.append(label_windows)
    train_windows_df = pd.DataFrame(columns=['window_values', 'masks', 'labels'])
    train_windows_df['labels'] = train_data_labels
    train_windows_df['masks'] = train_data_masks
    train_windows_df['window_values'] = train_data_windows
    # test
    test_data_windows = []
    test_data_masks = []
    test_data_labels = []
    
    for i in test_ids:
        feature_windows, mask_windows, label_windows= sliding_window(
            features[i], masks[i], y_labels[i], window_size=window_size, step_size=step_size)
        test_data_windows.append(feature_windows)
        test_data_masks.append(mask_windows)
        test_data_labels.append(label_windows)
    test_windows_df = pd.DataFrame(columns=['window_values', 'masks', 'labels'])
    test_windows_df['labels'] = test_data_labels
    test_windows_df['masks'] = test_data_masks
    test_windows_df['window_values'] = test_data_windows
    return [train_windows_df, test_windows_df]


# In[26]:


features_column_list = []
# order:  gps_speed_linacc_rot, gps_acc_lin_acc_rpt, full

features_column_list.append(['gps lat', 'gps lon', 'accuracy'
                            ,'rot. vector x', 'rot. vector y', 'rot. vector z', 'rot. vector c']) # best
features_column_list.append(['gps lat', 'gps lon'])
features_column_list.append(['gps lat', 'gps lon', 'linear acc. x', 'linear acc. y', 'linear acc. z',
                            'rot. vector x', 'rot. vector y', 'rot. vector z', 'rot. vector c'])


# In[27]:


model_name_list = []

model_name_list.append('gps_acc_rot_vec')
model_name_list.append('gps')
model_name_list.append('gps_lin_acc_rot_vec')


# In[28]:


print(model_name_list)


# In[29]:


test_windows_df_list = []
train_windows_df_list = []
for i, features in enumerate(features_column_list):
    [train_window_df, test_window_df] = buildWindows(features, 3)
    test_windows_df_list.append(test_window_df)
    train_windows_df_list.append(train_window_df)


# In[30]:


def getXYTrain(train_windows_df):
    X_train, X_train_masks, y_train = [],[],[]
    for index, row in train_windows_df.iterrows():
    
        X_train = X_train + row['window_values']
        X_train_masks = X_train_masks + row['masks']
        y_train = y_train + row['labels']

    y_train_new = []
    for i,window in enumerate(y_train):
        y_train_new.append(window[0])
    
    X_train = np.array(X_train)
    print(X_train.shape)
    y_train = np.array(y_train_new)
    print(y_train)
    
    X_train = np.nan_to_num(X_train, nan=-100)
    
    return [X_train, y_train]


# In[31]:


def getXYTest(test_windows_df):
    X_test, X_test_masks, y_test = [],[],[]
    for index, row in test_windows_df.iterrows():
    
        X_test = X_test + row['window_values']
        X_test_masks = X_test_masks + row['masks']
        y_test = y_test + row['labels']
        
    y_test_new = []
    for i,window in enumerate(y_test):
        y_test_new.append(window[0])

    X_test = np.array(X_test)
    print(X_test.shape)
    y_test = np.array(y_test_new)
    print(y_test)
    
    X_test = np.nan_to_num(X_test, nan=-100)
    
    return [X_test, y_test]


# In[32]:


# build x train, x test, y train y test and replace masking values nan
model_inputs = []
for i in range(0,3):
    print(i)
    X_train, y_train = getXYTrain(train_windows_df_list[i])
    X_test, y_test = getXYTest(test_windows_df_list[i])
    model_inputs.append([X_train, y_train, X_test, y_test])


# In[33]:


def defineModel(X_train):
    # partly from Chat GPT
    model = Sequential([
        Input(shape=(3, X_train.shape[2])),
        Masking(mask_value=-100),
        Bidirectional(LSTM(128, return_sequences=True)), 
        Dropout(0.2),
        Bidirectional(LSTM(256)),
        Dropout(0.2),
        Dense(3, activation='softmax')
    ])
    
    loss = tf.keras.losses.CategoricalCrossentropy(from_logits=False)
    optimizer = Adam(clipvalue=1.0)  # Clip gradients to [-1, 1]

    # Compile the model with the weighted loss function
    model.compile(
        optimizer=optimizer,
        loss=loss,
        metrics=['accuracy']
    )
    return model


# In[34]:


def trainModel(model, X_train, y_train, X_test, y_test):
    #prevent overfitting by stopping training if model stops improving
    early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    lr_scheduler = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5)

    # Training
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=500,
        batch_size=64,
        class_weight=class_weights,
        callbacks=[early_stopping, lr_scheduler]
    )
    
    return [history, model]


# In[35]:


# define models
# train
history_results = []
model_list = []
for i in range(0,3):
    model = defineModel(model_inputs[i][0])
    [history, model] = trainModel(model, model_inputs[i][0], model_inputs[i][1], model_inputs[i][2], model_inputs[i][3])
    history_results.append(history)
    model_list.append(model)
    intersection_def=""
    for j,num in enumerate(intersection_numbers):
        intersection_def=intersection_def+"_"+str(num)
    model_name = model_name_list[i]
    path = 'results/model'+intersection_def+"-"+model_name+'.keras'
    model.save(path)
    model_name = model_name_list[i]
    path2 = 'results/history'+intersection_def+"-"+model_name+'.npy'
    np.save(path2,history.history)


# In[36]:


intersection_def=""
for j,num in enumerate(intersection_numbers):
        intersection_def=intersection_def+"_"+str(num)


# In[37]:


# load model
model_list = []

model_list.append(load_model('results/model'+intersection_def+"-gps_acc_rot_vec.keras"))
model_list.append(load_model('results/model'+intersection_def+"-gps.keras"))
model_list.append(load_model('results/model'+intersection_def+"-gps_lin_acc_rot_vec.keras"))


# ### Evaluation of Test Data with different Distances

# In[38]:


# get cutoff point
def getCutOffPoint(gps_data_lat, gps_data_lon, center, cutoff):
    index = 0
    # To find cutoff for traces that have no points inside intersection
    min_point = (gps_data_lat[0], gps_data_lon[0])  # Use tuple instead of list
    min_distance = geopy.distance.geodesic((center[0], center[1]), (min_point[0], min_point[1])).m
    
    if len(gps_data_lat) != len(gps_data_lon):
        print("Length of coordinates mismatch.")
        return -1

    for i, _ in enumerate(gps_data_lat):
        point = (gps_data_lat[i], gps_data_lon[i])  # Ensure point is a tuple
        distance = geopy.distance.geodesic(center, point).m
        
        if min_distance > distance:
            min_distance = distance
            min_point = (gps_data_lat[i - 1], gps_data_lon[i - 1])
            index = i
           
        if distance < cutoff:
            index = i
            return (gps_data_lat[i - 1], gps_data_lon[i - 1]), index
        
    return min_point, index


# In[39]:


# get list of indexes where to cutoff traces
def cutOfTraces(trace_data, trace_ids, center, cutoff):
    cutoff_indexes = []
    
    for i,trace_id in enumerate(trace_ids):
        if i % 1 == 0:
            # check if distance to intersection < cut off
            gps_data_lat = trace_data['gps lat'][trace_id]
            gps_data_lon = trace_data['gps lon'][trace_id]
            cutoff_point, index = getCutOffPoint(gps_data_lat, gps_data_lon,center,cutoff)
            if cutoff_point != -1:
                #if index == 0:
                    ##print(trace_id)
                   # print("Length of cutoff porblematic.")
                cutoff_indexes.append(index)

    return cutoff_indexes


# In[42]:


# process list of cutoffs
def buildTestTraces(trace_data, trace_ids, test_windows_df, center, distance, window_size):
    indexes = cutOfTraces(trace_data, trace_ids, center, distance)
   
    # build new X_test
    X_test_new, y_test_new = [],[]
   
    for index, row in test_windows_df.iterrows():
        cutoff = indexes[index]-(window_size-1)
        
        X_test_new = X_test_new + row['window_values'][cutoff-1:cutoff]
        y_test_new = y_test_new + row['labels'][cutoff-1:cutoff]
            
    y_test_final = []
    for i,window in enumerate(y_test_new):
        y_test_final.append(window[0])        
    
    return X_test_new, y_test_final


# In[45]:


#compute scores for model
def computeScores(model, test_windows_df): 
    loaded_model = model
    window_size = 3

    data_gps = pd.DataFrame()
    # load all dataframes and concatenate
    for i, num in enumerate(intersection_numbers):
        file_path = 'data/clear_gps_data_for_'+str(num)+'_full_linear_interpolated.csv'
        # Load the dataset
        data_new = pd.read_csv(file_path)
        data_gps = pd.concat([data_gps, data_new], ignore_index=True)

    data_gps['gps lat'] = data_gps['gps lat'].apply(eval)
    data_gps['gps lon'] = data_gps['gps lon'].apply(eval)

    prediction_list = []
    y_true_list = []
    accuracy_list = []
    precision_list = []
    #recall_macro_list = []
    recall_weighted_list = []
    #f1_macro_list = []
    f1_weighted_list = []
    test_ids_sorted = test_ids.sort_values()
    for distance in range(2,45):
        X_test_new = []
        y_test_new = []
        base = 0
        lower_bound = 0
        # remember which ids where which intersection, need list of that, plus list of centers, left over for mixing intersections
        for j, value in enumerate(len_list):
            
                
            test_ids_new = test_ids[(test_ids_sorted >= lower_bound) & (test_ids_sorted < lower_bound+value)]
            lower_bound = value
            center = centers[j]
          
            test_windows_df_new = test_windows_df[base:(len(test_ids_new)+base)]
            test_windows_df_new = test_windows_df_new.reset_index(drop=True)
            #print(len(test_windows_df_new))
            base = len(test_ids_new)+base
            
            X_test, y_test = buildTestTraces(data_gps, test_ids_new, test_windows_df_new, center, distance, window_size) 
            X_test_new.extend(X_test)
            y_test_new.extend(y_test)

        X_test_new = np.array(X_test_new)
        y_test_new = np.array(y_test_new)    

        # Use the model for predictions
        predictions = loaded_model.predict(X_test_new)
        y_true_classes = np.argmax(y_test_new, axis=1)
        y_pred_classes = np.argmax(predictions, axis=1)
        prediction_list.append(predictions)
        y_true_list.append(y_true_classes)


        # Compute different evaluation metrics
        # accuracy
        accuracy = accuracy_score(y_true_classes, y_pred_classes) #proportion of correctly predicted labels
        accuracy_list.append(accuracy)
        # precision
        precision = precision_score(y_true_classes, y_pred_classes, average='weighted') # proportion of correctly predicted positive cases out of all predicted positive cases
        precision_list.append(precision)
        recall_weighted = recall_score(y_true_classes, y_pred_classes, average='weighted') 
        #proportion of correctly predicted positive cases out of all actual positive cases
        recall_weighted_list.append(recall_weighted)
        # F1 score
        #f1_macro = f1_score(y_true_classes, y_pred_classes, average='macro')
        f1_weighted = f1_score(y_true_classes, y_pred_classes, average='weighted')
        f1_weighted_list.append(f1_weighted)
       
    return [accuracy_list, precision_list, recall_weighted_list, f1_weighted_list]


# In[47]:


score_lists = []
for i, model in enumerate(model_list):
    print("Round", i)
    [accuracy_list, precision_list, recall_weighted_list, f1_weighted_list] = computeScores(model,test_windows_df_list[i])
    score_lists.append([accuracy_list, precision_list, recall_weighted_list, f1_weighted_list])


# ### Visualize Results

# In[48]:


# visualize results

# f1
x = range(2, 45)
# Generate a colormap
colors = plt.cm.viridis(np.linspace(0, 1, len(model_name_list)))
# Plot each list with a unique color
plt.figure(figsize=(8, 5))
for i, data in enumerate(score_lists):
    #print(data)
    color = colors[i]
    plt.plot(x, data[3], label=f"{model_name_list[i]}", color=color, marker='o')
    #fix text

# Add labels, legend, and title
plt.title('Weighted F1 Score of Models with Different Inputs')
plt.xlabel("Distance to Intersection Center (in meter)")
plt.ylabel("Weighted F1 Score")
plt.legend(frameon=False,loc='upper left', bbox_to_anchor=(1, 1))
plt.grid(True)
plt.savefig("results/comparison_f1_weighted"+intersection_def+".png",bbox_inches="tight")
# Show the plot
plt.show()


# In[49]:


# precision
x = range(2, 45)
# Generate a colormap
colors = plt.cm.viridis(np.linspace(0, 1, len(model_name_list)))
# Plot each list with a unique color
plt.figure(figsize=(8, 5))
for i, data in enumerate(score_lists):
    #print(data)
    color = colors[i]
    plt.plot(x, data[1], label=f"{model_name_list[i]}", color=color, marker='o')
    #fix text

# Add labels, legend, and title
plt.title('Precision Score of Models with Different Inputs')
plt.xlabel("Distance to Intersection Center (in meter)")
plt.ylabel("Precision Score")
plt.legend(frameon=False,loc='upper left', bbox_to_anchor=(1, 1))
plt.grid(True)
plt.savefig("results/comparison_precision"+intersection_def+".png",bbox_inches="tight")
# Show the plot
plt.show()


# In[50]:


# accuracy
x = range(2, 45)
# Generate a colormap
colors = plt.cm.viridis(np.linspace(0, 1, len(model_name_list)))
# Plot each list with a unique color
plt.figure(figsize=(8, 5))
for i, data in enumerate(score_lists):
    #print(data)
    color = colors[i]
    plt.plot(x, data[0], label=f"{model_name_list[i]}", color=color, marker='o')
    #fix text

# Add labels, legend, and title
plt.title('Accuracy Score of Models with Different Inputs')
plt.xlabel("Distance to Intersection Center (in meter)")
plt.ylabel("Accuracy Score")
plt.legend(frameon=False,loc='upper left', bbox_to_anchor=(1, 1))
plt.grid(True)
plt.savefig("results/comparison_accuracy"+intersection_def+".png",bbox_inches="tight")
# Show the plot
plt.show()


# In[51]:


# recall
x = range(2, 45)
# Generate a colormap
colors = plt.cm.viridis(np.linspace(0, 1, len(model_name_list)))
# Plot each list with a unique color
plt.figure(figsize=(8, 5))
for i, data in enumerate(score_lists):
    #print(data)
    color = colors[i]
    plt.plot(x, data[2], label=f"{model_name_list[i]}", color=color, marker='o')
    #fix text

# Add labels, legend, and title
plt.title('Weighted Recall Score of Models with Different Inputs')
plt.xlabel("Distance to Intersection Center (in meter)")
plt.ylabel("Weighted Recall Score")
plt.legend(frameon=False,loc='upper left', bbox_to_anchor=(1, 1))
plt.grid(True)
plt.savefig("results/comparison_recall_weighted"+intersection_def+".png",bbox_inches="tight")
# Show the plot
plt.show()


# #### Evaluation Probabilities

# In[52]:


def groupData(left_pred,right_pred,straight_pred):
    # group data
    prob_left_left = []
    prob_left_right = []
    prob_left_straight = []
    for i, pred in enumerate(left_pred):
        prob_left_left.append(pred[0])
        prob_left_right.append(pred[1])
        prob_left_straight.append(pred[2])
    prob_right_left = []
    prob_right_right = []
    prob_right_straight = []
    for i, pred in enumerate(right_pred):
        prob_right_left.append(pred[0])
        prob_right_right.append(pred[1])
        prob_right_straight.append(pred[2])
    prob_straight_left = []
    prob_straight_right = []
    prob_straight_straight = []
    for i, pred in enumerate(straight_pred):
        prob_straight_left.append(pred[0])
        prob_straight_right.append(pred[1])
        prob_straight_straight.append(pred[2])
    
    meanll = statistics.mean(prob_left_left)
    std_devll = []#statistics.stdev(prob_left_left)
    meanlr = statistics.mean(prob_left_right)
    std_devlr = []#statistics.stdev(prob_left_right)
    meanls = statistics.mean(prob_left_straight)
    std_devls = []#statistics.stdev(prob_left_straight)
    meanrl = statistics.mean(prob_right_left)
    std_devrl = []#statistics.stdev(prob_right_left)
    meanrr = statistics.mean(prob_right_right)
    std_devrr = []#statistics.stdev(prob_right_right)
    meanrs = statistics.mean(prob_right_straight)
    std_devrs = []#statistics.stdev(prob_right_straight)
    meansl = statistics.mean(prob_straight_left)
    std_devsl = []#statistics.stdev(prob_straight_left)
    meansr = statistics.mean(prob_straight_right)
    std_devsr = []#statistics.stdev(prob_straight_right)
    meanss = statistics.mean(prob_straight_straight)
    std_devss = []#statistics.stdev(prob_straight_straight)
    
    return [(meanll,std_devll),(meanlr,std_devlr),(meanls,std_devls),
           (meanrl,std_devrl),(meanrr,std_devrr),(meanrs,std_devrs),
           (meansl,std_devsl),(meansr,std_devsr),(meanss,std_devss)]


# In[53]:


def computeClasses(model, test_windows_df):
    loaded_model = model
    window_size = 3
    data_gps = pd.DataFrame()
    # load all dataframes and concatenate
    for i, num in enumerate(intersection_numbers):
        file_path = 'data/clear_gps_data_for_'+str(num)+'_full_linear_interpolated.csv'
        # Load the dataset
        data_new = pd.read_csv(file_path)
        data_gps = pd.concat([data_gps, data_new], ignore_index=True)
        
    data_gps['gps lat'] = data_gps['gps lat'].apply(eval)
    data_gps['gps lon'] = data_gps['gps lon'].apply(eval)

    prediction_list = []
    y_true_list = []
    accuracy_list = []
    precision_list = []
    #recall_macro_list = []
    recall_weighted_list = []
    #f1_macro_list = []
    f1_weighted_list = []
    test_ids_sorted = test_ids.sort_values()
    for distance in range(2,45):
        X_test_new = []
        y_test_new = []
        base = 0
        lower_bound = 0
        # remember which ids where which intersection, need list of that, plus list of centers 
        for j, value in enumerate(len_list):
            
            
                
            test_ids_new = test_ids[(test_ids_sorted >= lower_bound) & (test_ids_sorted < lower_bound+value)]
            lower_bound = value
            center = centers[j]
            #print(base)
            
            test_windows_df_new = test_windows_df[base:(len(test_ids_new)+base)]
            test_windows_df_new = test_windows_df_new.reset_index(drop=True)
            #print(len(test_windows_df_new))
            base = len(test_ids_new)+base
            
            X_test, y_test = buildTestTraces(data_gps, test_ids_new, test_windows_df_new, center, distance, window_size) 
            X_test_new.extend(X_test)
            y_test_new.extend(y_test)

        X_test_new = np.array(X_test_new)
        y_test_new = np.array(y_test_new)    
        # Use the model for predictions
       
        predictions = loaded_model.predict(X_test_new)
        y_true_classes = np.argmax(y_test_new, axis=1)
        y_pred_classes = np.argmax(predictions, axis=1)
        prediction_list.append(predictions)
        y_true_list.append(y_true_classes)

    # compute classes and averages
    means_left = []
    means_right = []
    means_straight = []
    means_lr = []
    means_ls = []
    means_rl = []
    means_rs = []
    means_sl = []
    means_sr = []
    left_pred = []
    right_pred = []
    straight_pred = []

    #print(y_test_new)
    #print(y_true_list)
    for k, y_true_class in enumerate(y_true_list):
        pred = prediction_list[k]
        for i, value in enumerate(y_true_class):
            if value == 0:
                left_pred.append(pred[i])
            elif value == 1:
                right_pred.append(pred[i])
            else:
                straight_pred.append(pred[i])
        #print(len(left_pred), len(right_pred), len(straight_pred))
        means_stds = groupData(left_pred,right_pred,straight_pred)
        means_left.append(means_stds[0][0])
        means_right.append(means_stds[4][0])
        means_straight.append(means_stds[8][0])
        means_lr.append(means_stds[1][0])
        means_ls.append(means_stds[2][0])
        means_rl.append(means_stds[3][0])
        means_rs.append(means_stds[5][0])
        means_sl.append(means_stds[6][0])
        means_sr.append(means_stds[7][0])
    return [means_left, means_right, means_straight, means_lr, means_ls, means_rl, means_rs, means_sl, means_sr]


# In[54]:


probabilities_lists = []
for i, model in enumerate(model_list):
    print("Round", i)
    [means_left, means_right, means_straight, means_lr, means_ls, means_rl, means_rs, means_sl, means_sr] = computeClasses(model,test_windows_df_list[i])
    probabilities_lists.append([means_left, means_right, means_straight, means_lr, means_ls, means_rl, means_rs, means_sl, means_sr])


# In[55]:


x = range(2, 45)
# Generate a colormap
colors = plt.cm.viridis(np.linspace(0, 1, len(model_name_list)))
# Plot each list with a unique color
plt.figure(figsize=(8, 5))
for i, data in enumerate(probabilities_lists):
    #print(data)
    color = colors[i]
    plt.plot(x, data[0], label=f"{model_name_list[i]}", color=color, marker='o')
    #fix text

# Add labels, legend, and title
plt.title('Correct Left Turning Prediction Probabilities of Models with Different Inputs')
plt.xlabel("Distance to Intersection Center (in meter)")
plt.ylabel("Prediction Probability")
plt.legend(frameon=False,loc='upper left', bbox_to_anchor=(1, 1))
plt.grid(True)
plt.savefig("results/comparison_left_turns"+intersection_def+".png",bbox_inches="tight")
# Show the plot
plt.show()


# In[56]:


x = range(2, 45)
# Generate a colormap
colors = plt.cm.viridis(np.linspace(0, 1, len(model_name_list)))
# Plot each list with a unique color
plt.figure(figsize=(8, 5))
for i, data in enumerate(probabilities_lists):
    #print(data)
    color = colors[i]
    plt.plot(x, data[1], label=f"{model_name_list[i]}", color=color, marker='o')
    #fix text

# Add labels, legend, and title
plt.title('Correct Right Turning Prediction Probabilities of Models with Different Inputs')
plt.xlabel("Distance to Intersection Center (in meter)")
plt.ylabel("Prediction Probability")
plt.legend(frameon=False,loc='upper left', bbox_to_anchor=(1, 1))
plt.grid(True)
plt.savefig("results/comparison_right_turns"+intersection_def+".png",bbox_inches="tight")
# Show the plot
plt.show()


# In[57]:


x = range(2, 45)
# Generate a colormap
colors = plt.cm.viridis(np.linspace(0, 1, len(model_name_list)))
# Plot each list with a unique color
plt.figure(figsize=(8, 5))
for i, data in enumerate(probabilities_lists):
    #print(data)
    color = colors[i]
    plt.plot(x, data[2], label=f"{model_name_list[i]}", color=color, marker='o')
    #fix text

# Add labels, legend, and title
plt.title('Correct Going Straight Prediction Probabilities of Models with Different Inputs')
plt.xlabel("Distance to Intersection Center (in meter)")
plt.ylabel("Prediction Probability")
plt.legend(frameon=False,loc='upper left', bbox_to_anchor=(1, 1))
plt.grid(True)
plt.savefig("results/comparison_straight_turns"+intersection_def+".png",bbox_inches="tight")
# Show the plot
plt.show()


# In[58]:


#graphs for all correct turning probs. per configuration
x = range(2, 45)
# Generate a colormap
colors = plt.cm.viridis(np.linspace(0, 1, len(model_name_list)))
# Plot each list with a unique color
plt.figure(figsize=(8, 5))
for i, data in enumerate(probabilities_lists):
    #print(data)
    color = colors[i]
    plt.plot(x, data[0], label="Prob. Left(Left Turns)", color=color, marker='o')
    plt.plot(x, data[1], label='Prob. Right(Right Turns)', color=color, marker='x')
    plt.plot(x, data[2], label='Prob. Straight(Going Straight)', color=color, marker='v')
    
    # Add labels, legend, and title
    plt.title(f"Correct Turning Prediction Probabilities of Model {model_name_list[i]}")
    plt.xlabel("Distance to Intersection Center (in meter)")
    plt.ylabel("Prediction Probability")
    plt.legend(frameon=False,loc='upper left', bbox_to_anchor=(1, 1))
    plt.grid(True)
    path ="results/comparison_turning_probs"+str(model_name_list[i])+intersection_def+".png"
    plt.savefig(path,bbox_inches="tight")
    # Show the plot
    plt.show()


# In[ ]:





# In[ ]:




