

from sklearn.metrics import accuracy_score, precision_recall_fscore_support,root_mean_squared_error
from sklearn.preprocessing import MultiLabelBinarizer
import editdistance
# We use the scipy implementation of Jonker-Volgenant algorithm for the linear sum assignment problem
from scipy.optimize import linear_sum_assignment



import numpy as np
import pandas as pd
from tqdm import tqdm
import json
import re
import nltk
import os
from nltk.translate.bleu_score import sentence_bleu
nltk.download('punkt')
from collections import Counter
from matplotlib import pyplot as plt    


def calculate_frequency_based_metrics(y_true, y_pred, exclude_last_class=True):
    """
    Calculate precision and recall for frequency distributions of classes.
    
    Parameters:
    -----------
    y_true : array-like
        Ground truth frequency distribution for each class
    y_pred : array-like
        Predicted frequency distribution for each class
    exclude_last_class : bool
        Whether to exclude the last class (NA class) from calculations
        
    Returns:
    --------
    dict : Dictionary containing precision, recall, and F1 score
    """
    # Convert to numpy arrays for easier manipulation
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # If excluding last class (NA), remove it from calculations
    if exclude_last_class:
        y_true = y_true[:-1]
        y_pred = y_pred[:-1]
    
    # Calculate total frequencies
    true_total = np.sum(y_true)
    pred_total = np.sum(y_pred)
    
    # Calculate the minimum frequency for each class
    correct_predictions = np.minimum(y_true, y_pred)
    total_correct = np.sum(correct_predictions)
    
    # Calculate precision and recall
    precision = total_correct / pred_total if pred_total > 0 else 0
    recall = total_correct / true_total if true_total > 0 else 0
    
    # Calculate F1 score
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    return {
        'precision': precision,
        'recall': recall,
        'f1': f1
    }







def Linear_sum_assignment(labels, predictions):
    '''
    Function to calculate the linear sum assignment between the labels and predictions
    '''

    
    # Process the labels and predictions
    labels,predictions = extract_values(labels, predictions, category="full")

    
    ground_truth = []
    predictions_ordered = []
    for index, label in enumerate(labels):
        prediction = predictions[index]

        cost_matrix = np.zeros((len(label), len(prediction)))
        for i, sub_label in enumerate(label):
            for j, pred in enumerate(prediction):
                cost_matrix[i, j] = editdistance.eval(sub_label, pred)

        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        #print("Row Indexes: ", row_ind, "Column Indexes: ", col_ind)

        ground_truth.append([label[i] for i in row_ind])
        predictions_ordered.append([prediction[i] for i in col_ind])

    return ground_truth, predictions_ordered


# accuracy = accuracy_score(cleaned_labels, cleaned_predictions)

# accuracy = accuracy_score(cleaned_labels, cleaned_predictions)

def fix_and_convert_to_float(s):

    if type(s) == float or type(s) == int:
        return s
    # Remove any extra periods or non-numeric characters except for one decimal point and the minus sign
    corrected_string = re.sub(r'(?<!^)-|[^0-9.-]', '', s)  # Keep one minus sign at the start, digits, one period, and remove other characters
    # Handle multiple periods
    parts = corrected_string.split('.')
    if len(parts) > 2:
        corrected_string = parts[0] + '.' + ''.join(parts[1:])
    
    try:
        # Preventing Squared error explosion because of large values hence cliping magnitude larger than canvas size
        if abs(float(corrected_string)) > 500:
            return float(500)
        return float(corrected_string)
    except ValueError:
        return 0.0 # Return 0.0 if the string is not a valid number
    

def edit_distance_frequency(labels, predictions):
    '''
    Function to calculate the edit distance between the labels and predictions
    '''
    edit_distance_list = []
    for label, prediction in zip(labels, predictions):

        label = np.array(label)
        prediction = np.array(prediction)

        difference = np.abs(label - prediction)
        distance = np.sum(difference, axis=0)

        edit_distance_list.append(distance)

    return np.mean(edit_distance_list)

def process_occlusion(list_of_results):
    results = []
    for val in list_of_results:
        inn_results = []
        for match in val:
            if match[0]:  # Direct "Yes" or "No" from "occlusion: Yes/No"
                inn_results.append(match[0])
            elif match[1]:  # "is not occluded" -> "No"
                inn_results.append("No")
            else:  # "is occluded" -> "Yes"
                inn_results.append("Yes")
        results.append(inn_results)
    return results

def labels_to_freq(class_labels,samples):

    label_counts = []
    for sample in samples:
        sample = [val.lower() for val in sample]
        count = Counter(sample)

        label_counts.append([count[label.lower()] if label.lower() in count else 0 for label in class_labels])
    
    return label_counts


def accuracy_score(labels,predictions):

    labels = np.array(labels)
    predictions = np.array(predictions)

    return np.mean(np.all(labels == predictions, axis=1))

def accuracy_part_wise(labels,predictions):
    acc = 0

    # Regex matcher for the shape type
    shape_regex = r"(?i)\b(Circle|Rectangle|Ellipse|Triangle|Square)\b" #(?i)
    # Regex matcher for the quadrant
    quadrant_regex = r"(?i)Q[1-4]" #(?i)
    # Regex matcher for the color
    color_regex =  r"(?i)\b(Orange|Red|Blue|Green|Yellow|magenta)\b"
    # Regex matcher for occulsion
    occlusion_regex = r'(?i)\bocclusion\b[:=\s]*(Yes|No)\b|is\s+(not\s+)?occluded'
    # Regex matcher for the  center coordinates
    center_coordinates_regex = r"(?i)\b\w*coordinates\w*\b[:=\s]*[\[\(]?([-?\d.]+),\s*([-?\d.]+)[\]\)]?"
    # Regex matcher for the rotation
    rotation_regex = r'(?i)\b\w*rotation\w*\b[:=\s]*([-?\d.]+)\s*(?:degree|degrees)?\b|\brotated\s*by\s*([-?\d.]+)\s*(?:degree|degrees)\b'


    correct_count = 0
    total_count = 5 # Total number of parts to match which is fixed to 5 as shape, quadrant, color, occlusion and whole output.
    # Look for the NA values in the labels and predictions if found return 0
    if 'NA' in labels or 'NA' in predictions:
        return 0.0
    
    # Look for shape type and see if they match or not
    shape_gt = re.findall(shape_regex, labels)
    shape_pred = re.findall(shape_regex, predictions)
    if shape_gt == shape_pred:
        correct_count += 1

    # Look for quadrant and see if they match or not
    quadrant_gt = re.findall(quadrant_regex, labels)
    quadrant_pred = re.findall(quadrant_regex, predictions)
    if quadrant_gt == quadrant_pred:
        correct_count += 1

    # Look for color and see if they match or not
    color_gt = re.findall(color_regex, labels)
    color_pred = re.findall(color_regex, predictions)
    if color_gt == color_pred:
        correct_count += 1

    # Look for occlusion and see if they match or not
    occlusion_gt = re.findall(occlusion_regex, labels)
    occlusion_pred = re.findall(occlusion_regex, predictions)
    if occlusion_gt == occlusion_pred:
        correct_count += 1

    # # Look for center coordinates and see if they match or not
    # center_coordinates_gt = re.findall(center_coordinates_regex, labels)
    # center_coordinates_pred = re.findall(center_coordinates_regex, predictions)
    # if center_coordinates_gt == center_coordinates_pred:
    #     correct_count += 1

    # # Look for rotation and see if they match or not
    # rotation_gt = re.findall(rotation_regex, labels)
    # rotation_pred = re.findall(rotation_regex, predictions)
    # if rotation_gt == rotation_pred:
    #     correct_count += 1

    # Finally matching the whole string
    if labels == predictions:
        correct_count += 1

    acc = correct_count/total_count

    return acc


# def precision_recall_f1_overall(labels,predictions):


#     # Regex definition 

#     # Regex matcher for the shape type
#     shape_regex = r"(?i)\b(Circle|Rectangle|Ellipse|Triangle|Square)\b" #(?i)
#     # Regex matcher for the quadrant
#     quadrant_regex = r"(?i)Q[1-4]" #(?i)
#     # Regex matcher for the color
#     color_regex =  r"(?i)\b(Orange|Red|Blue|Green|Yellow|magenta)\b"
#     # Regex matcher for occulsion
#     occlusion_regex = r'(?i)\bocclusion\b[:=\s]*(Yes|No)\b|is\s+(not\s+)?occluded'

#     for label, prediction in zip(labels, predictions):
#         for label_element, prediction_element in zip(label, prediction):

#             # Look for shape type and see if they match or not
#             shape_gt = re.findall(shape_regex, label_element)
#             shape_pred = re.findall(shape_regex, prediction_element)

#             shape_precision, shape_recall, shape_f1, _ = precision_recall_fscore_support(shape_gt, shape_pred, average='macro')



#             # Look for quadrant and see if they match or not
#             quadrant_gt = re.findall(quadrant_regex, label_element)
#             quadrant_pred = re.findall(quadrant_regex, prediction_element)



#             # Look for color and see if they match or not
#             color_gt = re.findall(color_regex, label_element)
#             color_pred = re.findall(color_regex, prediction_element)

#             # Look for occlusion and see if they match or not
#             occlusion_gt = re.findall(occlusion_regex, label_element)
#             occlusion_pred = re.findall(occlusion_regex, prediction_element)



#     precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average='macro')
#     return {
#         "precision": precision,
#         "recall": recall,
#         "f1": f1
#     }

def precision_recall_f1(labels,predictions):
    labels = np.array(labels)
    predictions = np.array(predictions)


    precisions, recalls, f1s = [], [], []

    for label, prediction in zip(labels, predictions):
        result = calculate_frequency_based_metrics(label, prediction, exclude_last_class=True)
        precisions.append(result['precision'])
        recalls.append(result['recall'])
        f1s.append(result['f1'])


    return {
        "precision": np.mean(precisions),
        "recall": np.mean(recalls),
        "f1": np.mean(f1s),
        # "precision_per_class": precisions,
        # "recall_per_class": recalls,
        # "f1_per_class": f1s
    }

def accuracy_score2(labels,predictions):
    overall_accuracy = 0
    accuracy_element_list = []
    accuracy_sub_element_list = []
    for label, prediction in zip(labels, predictions):
        for label_element, prediction_element in zip(label, prediction):
            accuracy_sub_element_list.append(accuracy_part_wise(label_element,prediction_element))
        accuracy_element_list.append(np.mean(accuracy_sub_element_list))
    overall_accuracy = np.mean(accuracy_element_list)
    return overall_accuracy,accuracy_element_list



def process_labels_preds(labels,predictions,classes = None,numeric=False,coordinate=False):
        
        # Ensure that the MultiLabelBinarizer is provided for non-numeric labels
        if classes is None and numeric is False and coordinate is False:
            raise ValueError("MultiLabelBinarizer is required for non-numeric labels,setting one up")
        
        if coordinate and numeric:
            print("Coordinate labels are non-numeric for convenent parsing, setting numeric to False")
            numeric = False

    # If the number of predictions is less than the number of labels, extend the predictions list with empty lists th
        if len(labels) > len(predictions):
            predictions.extend([[]]*(len(labels) - len(predictions)))

        # padding the empty lists or smaller list with NA values to make the length of both lists equal
        for index,label in enumerate(labels):
            # For empty predictions we will add NA values to the predictions for accruacy calculation 
            if len(predictions[index]) == 0:
                if numeric:
                    predictions[index] = [0]*len(label)
                else:
                    predictions[index] = ['NA']*len(label)
            # For underpredictions i.e if the model detects less lables than the ground truth we will add NA values or for numerics 
            # we will add 0 to the predictions for accruacy calculation
            elif len(predictions[index]) < len(label):
                if numeric:
                    predictions[index].extend([0]*(len(label) - len(predictions[index])))
                else:
                    predictions[index].extend(['NA']*(len(label) - len(predictions[index])))
            # For overpredictions i.e if the model detects more lables than the ground truth we will add NA values to the ground truth for accruacy calculation
            elif len(predictions[index]) > len(label):
                if numeric:
                    label.extend([0]*(len(predictions[index]) - len(label)))
                else:
                    label.extend(['NA']*(len(predictions[index]) - len(label)))
        if numeric :
            labels = [[float(x) for x in label] for label in labels]
            predictions = [[float(fix_and_convert_to_float(x)) for x in prediction] for prediction in predictions]
            seq = labels + predictions
            max_len = max(len(s) for s in seq)
            labels = [s + [0]*(max_len - len(s)) for s in labels]
            predictions = [s + [0]*(max_len - len(s)) for s in predictions]
            return np.array(labels),np.array(predictions)
        elif coordinate:
            return labels,predictions
        else:

            return labels_to_freq(classes,labels),labels_to_freq(classes,predictions) 


def extract_values(groundtruth,preds,category="shapes"):

    labels = []
    predictions = []

    if category == "center_coordinates" or category == "rotation":
        gt_sentence = groundtruth
        preds_sentence = preds
    else:
        gt_sentence = [x['conversations'][1]['content'] for x in groundtruth]
        preds_sentence = preds


    if category == "shapes":
        classes=np.array(['Circle', 'Rectangle', 'Ellipse', 'Triangle', 'Square','NA'])

        shape_regex = r"(?i)\b(Circle|Rectangle|Ellipse|Triangle|Square)\b" #(?i)
        labels = [re.findall(shape_regex, x) for x in gt_sentence]
        predictions = [re.findall(shape_regex, x) for x in preds_sentence]


        return process_labels_preds(labels,predictions,classes)
    
    elif category == "full":

        labels = [x.split("\n")[1:len(x.split("\n")) - 1] for x in gt_sentence]
        predictions = [x.split("\n")[1:] for x in preds_sentence]


        return process_labels_preds(labels,predictions,classes=None,coordinate=True)
    elif category == "quadrant":
        classes=np.array(['Q1', 'Q2', 'Q3', 'Q4','NA'])

        quadrant_regex = r"(?i)Q[1-4]" #(?i)
        labels = [re.findall(quadrant_regex, x) for x in gt_sentence]
        predictions = [re.findall(quadrant_regex, x) for x in preds_sentence]


        return process_labels_preds(labels,predictions,classes)
        
    elif category == "center_coordinates":
        center_coordinates_regex = r"(?i)\b\w*coordinates\w*\b[:=\s]*[\[\(]?([-?\d.]+),\s*([-?\d.]+)[\]\)]?"
        
        labels = [re.findall(center_coordinates_regex, x[0]) for x in gt_sentence]
        predictions = [re.findall(center_coordinates_regex, x[0]) for x in preds_sentence]


        return process_labels_preds(labels,predictions,numeric=False,coordinate=True)
    elif category == "color":
        classes=np.array(['Orange', 'Red', 'Blue', 'Green', 'Yellow','magenta','NA'])
        
        color_regex =  r"(?i)\b(Orange|Red|Blue|Green|Yellow|magenta)\b"
        labels = [re.findall(color_regex, x) for x in gt_sentence]
        predictions = [re.findall(color_regex, x) for x in preds_sentence]

        

        return process_labels_preds(labels,predictions,classes)

    elif category == "rotation":
        rotation_regex = r'(?i)\b\w*rotation\w*\b[:=\s]*([-?\d.]+)\s*(?:degree|degrees)?\b|\brotated\s*by\s*([-?\d.]+)\s*(?:degree|degrees)\b'


        labels = [[val[0] if val[0] else val[1] for val in re.findall(rotation_regex, x[0])] for x in gt_sentence]
        predictions = [[val[0] if val[0] else val[1] for val in re.findall(rotation_regex, x[0])] for x in preds_sentence]

    
        return process_labels_preds(labels,predictions,numeric=True)
    elif category == "occlusion":
        classes=np.array(['Yes', 'No','NA'])
        
        occlusion_regex = r'(?i)\bocclusion\b[:=\s]*(Yes|No)\b|is\s+(not\s+)?occluded'

        labels = process_occlusion([re.findall(occlusion_regex, x) for x in gt_sentence])
        predictions = process_occlusion([re.findall(occlusion_regex, x) for x in preds_sentence])


        return process_labels_preds(labels,predictions,classes)
    else:
        assert False, "only shapes,quadrant,center_coordinates,color,rotation,occlusion are supported"

def task_wise_accuracy(cleaned_predictions_path,cleaned_labels_path):
    # Calculate accuracy for each task

    file_name = cleaned_predictions_path.split("/")[-1].split(".")[0]


    df = pd.read_csv(cleaned_predictions_path)
    cleaned_predictions = list(df['0'])

    cleaned_labels = json.load(open(cleaned_labels_path))


    label,prediction = Linear_sum_assignment(cleaned_labels, cleaned_predictions)
    accuracy_total,accuracy_list = accuracy_score2(label, prediction)
    # precision_recall_f1_total = precision_recall_f1_overall(label, prediction)

    accuracy_hist_fig = pd.DataFrame(accuracy_list).plot.hist()

    shapes_labels,shapes_predictions = extract_values(cleaned_labels,cleaned_predictions,category="shapes")
    
    edit_distance_shapes = edit_distance_frequency(shapes_labels, shapes_predictions)
    accuracy_shapes = accuracy_score(shapes_labels, shapes_predictions)
    precision_recall_f1_shapes = precision_recall_f1(shapes_labels, shapes_predictions)

    quadrant_labels,quadrant_predictions = extract_values(cleaned_labels,cleaned_predictions,category="quadrant")
    edit_distance_quadrant = edit_distance_frequency(quadrant_labels, quadrant_predictions)
    accuracy_quadrant = accuracy_score(quadrant_labels, quadrant_predictions)
    precision_recall_f1_quadrant = precision_recall_f1(quadrant_labels, quadrant_predictions)

    center_coordinates_labels,center_coordinates_predictions = Linear_sum_assignment(cleaned_labels, cleaned_predictions)
    center_coordinates_labels,center_coordinates_predictions = extract_values(center_coordinates_labels,center_coordinates_predictions,category="center_coordinates")
    # center_coordinates_regex = r"(?i)\b\w*coordinates\w*\b[:=\s]*[\[\(]?([-?\d.]+),\s*([-?\d.]+)[\]\)]?"
        
    # labels = [re.findall(center_coordinates_regex, x[0]) for x in center_coordinates_labels]
    # predictions = [re.findall(center_coordinates_regex, x[0]) for x in center_coordinates_predictions]
    # labels,predictions = process_labels_preds(labels,predictions,numeric=False,coordinate=True)
    average_mse = []
    for label, prediction in zip(center_coordinates_labels, center_coordinates_predictions):
        
        
        # Extract x and y coordinates
        labels_x, labels_y = zip(*[(0, 0) if i == 'NA' else (float(i[0]), float(i[1])) for i in label])
        targets_x, targets_y = zip(*[(0, 0) if i == 'NA' else (float(fix_and_convert_to_float(i[0])), float(fix_and_convert_to_float(i[1]))) for i in prediction])
        mse_x = root_mean_squared_error(labels_x,targets_x)
        mse_y = root_mean_squared_error(labels_y,targets_y)
        # MSE score calculation for each pair
        average_mse.append(mse_x + mse_y)
    
    center_coord_mse_hist_fig = pd.DataFrame(average_mse).plot.hist(label="MSE")
    MSE_center_coordinates = np.mean(average_mse)

    color_labels,color_predictions = extract_values(cleaned_labels,cleaned_predictions,category="color")
    edit_distance_color = edit_distance_frequency(color_labels, color_predictions)
    accuracy_color = accuracy_score(color_labels, color_predictions)

    precision_recall_f1_color = precision_recall_f1(color_labels, color_predictions)


    rotation_labels,rotation_predictions = Linear_sum_assignment(cleaned_labels, cleaned_predictions)
    rotation_labels,rotation_predictions = extract_values(rotation_labels,rotation_predictions,category="rotation")
    # rotation_regex = r'(?i)\b\w*rotation\w*\b[:=\s]*([-?\d.]+)\s*(?:degree|degrees)?\b|\brotated\s*by\s*([-?\d.]+)\s*(?:degree|degrees)\b'
    # labels = [re.findall(rotation_regex, x[0]) for x in rotation_labels]
    # predictions = [re.findall(rotation_regex, x[0]) for x in rotation_predictions]
    # labels,predictions = process_labels_preds(labels,predictions,numeric=True,coordinate=False)

    rotation_mse_element_wise = []
    for label, prediction in zip(rotation_labels, rotation_predictions):
        rotation_mse_element_wise.append(root_mean_squared_error(label,prediction))
        
    rotation_mse_hist_fig = pd.DataFrame(average_mse).plot.hist(label="MSE")
    MSE_rotation = np.mean(rotation_mse_element_wise)


    occlusion_labels,occlusion_predictions = extract_values(cleaned_labels,cleaned_predictions,category="occlusion")
    edit_distance_occlusion = edit_distance_frequency(occlusion_labels, occlusion_predictions)
    accuracy_occlusion = accuracy_score(occlusion_labels, occlusion_predictions)

    precision_recall_f1_occlusion = precision_recall_f1(occlusion_labels, occlusion_predictions)
    
    os.makedirs("./task_wise_metric", exist_ok=True)
    
    # Saving the histograms
    accuracy_hist_fig.set_title("Custom Accuracy Histogram")
    accuracy_hist_fig.set_xlabel("Accuracy")
    accuracy_hist_fig.figure.savefig(f'./task_wise_metric/{file_name}_accuracy_histogram.png')
    center_coord_mse_hist_fig.set_title("Center Coordinates MSE Histogram")
    center_coord_mse_hist_fig.set_xlabel("MSE")
    center_coord_mse_hist_fig.figure.savefig(f'./task_wise_metric/{file_name}_center_coord_mse_histogram.png')
    rotation_mse_hist_fig.set_title("Rotation MSE Histogram")
    rotation_mse_hist_fig.set_xlabel("MSE")
    rotation_mse_hist_fig.figure.savefig(f'./task_wise_metric/{file_name}_rotation_mse_histogram.png')

    results = {
        'accuracy_total': accuracy_total,
        'accuracy_shapes': accuracy_shapes,
        'avg_edit_distance_shapes': edit_distance_shapes,
        'accuracy_Quadrant': accuracy_quadrant,
        'avg_edit_distance_quadrant': edit_distance_quadrant,
        'MSE_center_coordinates': MSE_center_coordinates,
        'accuracy_color': accuracy_color,   
        'avg_edit_distance_color': edit_distance_color,
        'MSE_rotation': MSE_rotation,
        'accuracy_occlusion': accuracy_occlusion,
        'avg_edit_distance_occlusion': edit_distance_occlusion,
        'precision_recall_f1_shapes': precision_recall_f1_shapes,
        'precision_recall_f1_quadrant': precision_recall_f1_quadrant,
        'precision_recall_f1_color': precision_recall_f1_color,
        'precision_recall_f1_occlusion': precision_recall_f1_occlusion,
        'precision_recall_f1_total': {
            "precision": np.mean([precision_recall_f1_shapes['precision'], precision_recall_f1_quadrant['precision'], precision_recall_f1_color['precision'], precision_recall_f1_occlusion['precision']]),
            "recall": np.mean([precision_recall_f1_shapes['recall'], precision_recall_f1_quadrant['recall'], precision_recall_f1_color['recall'], precision_recall_f1_occlusion['recall']]),
            "f1": np.mean([precision_recall_f1_shapes['f1'], precision_recall_f1_quadrant['f1'], precision_recall_f1_color['f1'], precision_recall_f1_occlusion['f1']])
        }
    }

    # write to file

    # check the path
    os.makedirs("./task_wise_metric", exist_ok=True)
    pd.DataFrame(results.items(), columns=['Task', 'Accuracy']).to_csv(f'./task_wise_metric/{file_name}_task_wise_accuracy.csv', index=False)
    
    return results


def main():

    
    Sentence_path = "./Sentence_GT/"
    Tuple_path = "./Tuple_GT/"
    pred_path = "./output_sentence/"

    path_to_predictions = [ pred_path+ path for path in sorted([path for path in os.walk(pred_path)][0][2])]
    
    # Sentence data
    #path_to_labels_sentence = [Sentence_path +  path for path in  sorted([path for path in os.walk(Sentence_path)][0][2])]

    path_to_labels_tuple = [Tuple_path + path for path in sorted([ path for path in os.walk(Tuple_path)][0][2])]

    

    
    #########################################################################################3
    # Set the path for ground truth in sentence or tuple format

    #path_to_labels = path_to_labels_sentence # Sentence Mode
    path_to_labels = path_to_labels_tuple # Tuple Mode
    #########################################################################################3


    for itr,path in enumerate(path_to_predictions):
        print("\n\nEvaluating for ",path.split("/")[-1].split(".")[0])
        metrics = task_wise_accuracy(path,path_to_labels[itr])
        print(metrics)
        print("##############################################")

if __name__ == "__main__":
    main()
