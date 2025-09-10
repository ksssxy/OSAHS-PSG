import numpy as np
from scipy.stats import linregress
import antropy as ant
from datetime import datetime, timedelta
import os
import mne
import re

def compute_spo2_features(spo2_data):
    features = []

    for epoch in spo2_data:
        feature_vector = []
        # statistical characteristics
        Smini = np.min(epoch)
        Smean = np.mean(epoch)
        Svari = np.var(epoch)
        CorreC = np.corrcoef(epoch, np.arange(len(epoch)))[0, 1]
        feature_vector.extend([Smini, Smean, Svari, CorreC])
        # zero-crossing
        zero_crossings = np.where(np.diff(np.sign(epoch - Smean)))[0]
        NumZC = len(zero_crossings)
        feature_vector.append(NumZC)
        # slope
        slope, intercept, _, _, _ = linregress(np.arange(len(epoch)), epoch)
        feature_vector.extend([slope, abs(slope), intercept])
        # Calculate Dmean (mean change computed over 12-second intervals).
        num_intervals = len(epoch) // 12
        means_per_interval = [np.mean(epoch[i * 12:(i + 1) * 12]) for i in range(num_intervals)]
        Dmean = np.mean(np.abs(np.diff(means_per_interval))) if len(means_per_interval) > 1 else 0
        feature_vector.append(Dmean)
        # Compute the cumulative time tsaX
        for threshold in [70, 80, 85, 90, 95]:
            feature_vector.append(np.sum(epoch < threshold))
        # ODIS
        baseline = np.mean(np.sort(epoch)[-int(0.2 * len(epoch)):])  # Take the mean of the top 20 % highest values.
        for x in [2, 3, 4, 5]:
            feature_vector.append(np.sum(epoch < (baseline - x)))
        # ODIxy
        for x in [2, 3, 4, 5]:
            for y in [1, 3, 5]:
                below_threshold = epoch < (baseline - x)
                durations = np.diff(np.where(np.concatenate(([0], below_threshold, [0])))[0])
                count = np.sum(durations >= y)
                feature_vector.append(count)
        # CTM
        second_order_diff = np.diff(epoch, n=2)
        for r in [0.25, 0.50, 0.75, 1.00]:
            feature_vector.append(np.sum(np.abs(second_order_diff) < r))
        # complexity measures
        feature_vector.append(ant.lziv_complexity(epoch))
        feature_vector.append(ant.app_entropy(epoch, order=2, metric='chebyshev'))
        features.append(feature_vector)

    return np.array(features)

########### extract epoch index ##########
def time_to_seconds(x, time_str):
    x_dt = datetime.strptime(x, '%H:%M:%S')
    time_str_dt = datetime.strptime(time_str, '%H:%M:%S')
    
    if x_dt < time_str_dt and time_str_dt.time() >= x_dt.time():
        x_dt += timedelta(days=1)
    delta = x_dt - time_str_dt
    return abs(delta.total_seconds())

def extract_epoch(info_df, str, time_str):
    osa_list = []
    osa_df = info_df[info_df['Type'].str.contains(str)]
    # delete rows where 'Duration' > 150
    osa_df = osa_df[osa_df['Duration'] <= 150]
    # calculate the time difference between each row and the starting point, and the end time of each row
    for _, row in osa_df.iterrows():
        begin_time = time_to_seconds(row['Time'], time_str)
        end_time = begin_time + row['Duration']
        begin_epoch = int(begin_time // 30)
        end_epoch = int(end_time // 30)
        if begin_epoch == end_epoch:
            osa_list.append(begin_epoch)
        else:
            osa_list.extend(range(begin_epoch + 1, end_epoch))
            if (begin_epoch + 1) * 30 - begin_time >= 5:
                osa_list.append(begin_epoch)
            if end_time - end_epoch * 30 >= 5:
                osa_list.append(end_epoch)
    return osa_list

####################### read edf file ######################
def extract_edf_file(folder_path):
    files = [file for file in os.listdir(folder_path) if file.endswith(".edf")]    
    sorted_files = sorted(files, key=lambda x: int(re.search(r'sub\d+-(\d+)\.edf', x).group(1)))
    return sorted_files

def read_edf_files(edf_file_path, chan_names):
    edf_file_list = extract_edf_file(edf_file_path)

    raws = [mne.io.read_raw_edf(os.path.join(edf_file_path,f), include=chan_names, preload=True) for f in edf_file_list]
    raw_concatenated = mne.concatenate_raws(raws)
    raw_concatenated.annotations.delete(raw_concatenated.annotations.description == 'EDGE')
    
    # duration_seconds = raw_concatenated.n_times / raw_concatenated.info['sfreq']
    # print("Duration of the recording (seconds):", duration_seconds)
    return raw_concatenated
