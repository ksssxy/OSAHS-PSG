import mne
import numpy as np
from featuresfunctions import compute_spo2_features
from featuresfunctions import extract_epoch, time_to_seconds
from featuresfunctions import read_edf_files
import os
import pandas as pd
import heartpy as hp
from scipy.signal import resample
from hrvanalysis import remove_outliers, remove_ectopic_beats, interpolate_nan_values
from hrvanalysis import get_time_domain_features, get_frequency_domain_features, get_poincare_plot_features, get_csi_cvi_features
import yasa
import yasa

#################################################### parameters ########################################################
# filtering parameters
l_freq = 0.5
h_freq = 50
#################################################### path ########################################################
# channel names
chan_names = ['EEG F3-A2','EEG F4-A1', 'ECG II', 'SpO2']

# edf folder path
edf_path = "../original_data/edf"

# save folder path
save_folder_path = "../features"

# EEG save folder path
eeg_save_folder_path = os.path.join(save_folder_path, "EEG")
if not os.path.exists(eeg_save_folder_path):
    os.makedirs(eeg_save_folder_path)
# ECG save folder path
ecg_save_folder_path = os.path.join(save_folder_path, "ECG")
if not os.path.exists(ecg_save_folder_path):
    os.makedirs(ecg_save_folder_path)
# SpO2 save folder path
spo2_save_folder_path = os.path.join(save_folder_path, "SPO2")
if not os.path.exists(spo2_save_folder_path):
    os.makedirs(spo2_save_folder_path)
# labels save folder path
label_save_folder_path = os.path.join(save_folder_path, "labels")
if not os.path.exists(label_save_folder_path):
    os.makedirs(label_save_folder_path)


for ind in range(70):
    # events csv folder path
    csv_path = "../original_data/event_annotations"
    key = f"sub{ind+1:02d}"
    
    # read edf file
    if ind+1 <= 24:
        raw = mne.io.read_raw_edf(os.path.join(edf_path, key, key + ".edf"), include=chan_names, preload=True)
    else:
        raw = read_edf_files(os.path.join(edf_path, key), chan_names)
        
    # read csv file
    csv_path = os.path.join(csv_path, key + ".csv")
    
    # begin time
    time_str = raw.info['meas_date'].strftime('%H:%M:%S')
    # frequency
    freq = raw.info['sfreq']

    if raw.info['nchan'] != 4:
        # The number of PSG data channels for the current subject does not match.
        print(f"!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!The number of PSG data channels for the current subject does not match. -> Subject: {key}")
        continue

    raw.set_channel_types({"ECG II": "ecg", "SpO2": "misc"}) 

    ####################################################### EEG ########################################################
    eeg_name = 'EEG F3-A2'
    # create a SleepStaging instance
    stager = yasa.SleepStaging(raw=raw.copy().pick([eeg_name]), eeg_name=eeg_name)
    # extract EEG features
    features = stager.get_features()
    filtered_columns = [col for col in features.columns if 'c7' not in col and 'p2' not in col and 'time' not in col]
    filtered_features = features[filtered_columns]
    # print(filtered_columns)
    eeg_feature = filtered_features.to_numpy()
    ############################################################################################################
    epochs = mne.make_fixed_length_epochs(raw, duration=30.0, preload=True, reject_by_annotation=False, proj=True, overlap=0.0, id=1, verbose=None)

    # if len(epochs) != eeg_feature.shape[0]:
    #     print(f"key:{key} epochs.shape[0]:{len(epochs)}, eeg_feature.shape[0]:{eeg_feature.shape[0]}")

    ################################################### ECG #####################################################
    ecg_pre = epochs.copy().pick(['ECG II']).get_data().squeeze()
    freq_ecg = freq

    ecg_features = []
    ecg_bad_segments = []
    for i in range(len(ecg_pre)):

        local_freq_ecg = freq_ecg
        filtered_segment = hp.filter_signal(ecg_pre[i], cutoff=0.05, sample_rate=local_freq_ecg, filtertype='notch')

        if local_freq_ecg < 500:
            filtered_segment = resample(filtered_segment, len(filtered_segment) * 2)
            local_freq_ecg *= 2  

        # ECG feature extraction
        try:
            wd, m = hp.process(hp.scale_data(filtered_segment), local_freq_ecg)

            # detect abnormal heart rate
            if m['bpm'] < 40 or m['bpm'] > 180:
                raise Exception(f"abnormal heart rate: {m['bpm']}")
            
            rr_intervals_list = [pair[1] - pair[0] for pair in wd['RR_indices']]
            # This remove outliers from signal
            rr_intervals_without_outliers = remove_outliers(rr_intervals=rr_intervals_list,  
                                                            low_rri=300, high_rri=2000)
            # This replace outliers nan values with linear interpolation
            interpolated_rr_intervals = interpolate_nan_values(rr_intervals=rr_intervals_without_outliers,
                                                            interpolation_method="linear")
            # This remove ectopic beats from signal
            nn_intervals_list = remove_ectopic_beats(rr_intervals=interpolated_rr_intervals, method="malik")
            # This replace ectopic beats nan values with linear interpolation
            interpolated_nn_intervals = interpolate_nan_values(rr_intervals=nn_intervals_list)
            
            time_domain_features = get_time_domain_features(interpolated_nn_intervals)
            frequency_domain_features = get_frequency_domain_features(interpolated_nn_intervals, sampling_frequency=local_freq_ecg)
            csi_cvi_features = get_csi_cvi_features(interpolated_nn_intervals)
            sd_features = get_poincare_plot_features(interpolated_nn_intervals)

            f = {}
            f.update(time_domain_features)
            f.update(frequency_domain_features)
            f.update(csi_cvi_features)
            f.update(sd_features)

            feature_keys = sorted(f.keys())  
            
            cur_ecg_features = [f[key] for key in feature_keys]
            # check for NaN or infinite values
            if np.isnan(cur_ecg_features).any() or np.isinf(cur_ecg_features).any():
                ecg_bad_segments.append(i)
                ecg_features.append(np.zeros(len(cur_ecg_features)))
            else:
                ecg_features.append(cur_ecg_features)

        except hp.exceptions.BadSignalWarning:
            ecg_bad_segments.append(i)
            ecg_features.append(np.zeros(len(cur_ecg_features)))
        except Exception as e:
            ecg_bad_segments.append(i)
            ecg_features.append(np.zeros(len(cur_ecg_features)))

    ecg_features = np.array(ecg_features)
    ########################################################### SpO2 ########################################################
    spo2 = epochs.copy().pick(['SpO2'])
    
    # resampled
    spo2.resample(1, npad="auto")
    spo2_data = spo2.get_data().squeeze()

    # bad segments
    spo2_bad_segments = []
    for i in range(spo2_data.shape[1]):
        if np.any(spo2_data[:, i] < 50):
            spo2_bad_segments.append(i)

    spo2_features = compute_spo2_features(spo2_data)
    ########################################################## labels #######################################################
    info_df = pd.read_csv(csv_path)
    
    osa_list = []
    msa_list = []
    csa_list = []
    hyp_list = []

    ######### check data #########
    if(info_df['Epoch'].iloc[0] == 1):
        if(info_df['Time'].iloc[0] == time_str):
            print(f"subject_{key} match")
        else:
            print(info_df['Time'].iloc[0])
            print(f"subject_{key} not match")
    else:
        epoch_index = info_df['Epoch'].iloc[0]
        epoch_time = time_to_seconds(info_df['Time'].iloc[0], time_str)
        if(epoch_time//30 == epoch_index-1):
            print(f"subject_{key} match")
        else:
            print(f"!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!subject_{key} not match")
    #################################
    info_df['Epoch'] = info_df['Epoch'] - 1

    if info_df['Epoch'].max() >= spo2_data.shape[0]:
        print(f"subject_{key} info_df['Epoch'].max():{info_df['Epoch'].max()}, epochs.shape[0]:{spo2_data.shape[0]}")

    info_df = info_df[info_df['Epoch'] != spo2_data.shape[0]]
    ###################################

    osa_list = [epoch for epoch in extract_epoch(info_df, "OSA", time_str) if epoch < spo2_features.shape[0]]
    msa_list = [epoch for epoch in extract_epoch(info_df, "MSA", time_str) if epoch < spo2_features.shape[0]]
    csa_list = [epoch for epoch in extract_epoch(info_df, "CSA", time_str) if epoch < spo2_features.shape[0]]
    hyp_list = [epoch for epoch in extract_epoch(info_df, "Hypopnea", time_str) if epoch < spo2_features.shape[0]]
    
    labels = np.zeros(spo2_features.shape[0], dtype=int)
    # print(f"bad_ecg_length:{len(ecg_bad_segments)}")
    # print(f"bad_spo2_length:{len(spo2_bad_segments)}")

    # update labels
    labels[osa_list] = 1
    labels[msa_list] = 2
    labels[csa_list] = 3
    labels[hyp_list] = 4
    labels[ecg_bad_segments] = -1
    labels[spo2_bad_segments] = -1

    ############################## save features ##############################
    np.save(os.path.join(eeg_save_folder_path, f"{ind+1:02d}_eeg_features.npy"), eeg_feature)
    np.save(os.path.join(ecg_save_folder_path, f"{ind+1:02d}_ecg_features.npy"), ecg_features)
    np.save(os.path.join(spo2_save_folder_path, f"{ind+1:02d}_spo2_features.npy"), spo2_features)
    np.save(os.path.join(label_save_folder_path, f"{ind+1:02d}_labels.npy"), labels)



