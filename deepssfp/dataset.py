import os.path
import numpy as np
import matplotlib.pyplot as plt
from enum import Enum
from deepssfp import dataloader, dataformatter, recon

# 'SyntheticBanding:1_3->2_4': 'SyntheticBanding'
modes = ['BandRemoval:4', 'BandRemoval:2', 'SyntheticBanding', 'SuperFOV', 'SuperFOVi']

class DataMode(Enum):
    BandRemoval4 = 'BandRemoval:4'
    BandRemoval2 = 'BandRemoval:2'
    SyntheticBanding = 'SyntheticBanding'
    SyntheticBanding2 = 'SyntheticBanding:2'
    SyntheticBandingSuperFOVi = 'SyntheticBanding:SuperFOVi' 
    SuperFOV = 'SuperFOV'
    SuperFOVi = 'SuperFOVi'

class Dataset:

    def __init__(self, mode, input_data=None, output_data=None, ratio = 0.8, stats_faction : float = 1.0, scaler = None, verbose=True,
                 val_ratio : float = 0.1, groups = None, group_size = None):
        """Initialize Dataset with either provided data or loaded data.
            
            Parameters
            ----------
            mode : str
                One of the supported modes from modes list
            input_data : ndarray, optional
                Input data of shape [slices, height, width, phase_cycles]
            output_data : ndarray, optional
                Output/target data of shape [slices, height, width, channels]
            ratio : float
                Fraction of the data that is not test data. The test set is the
                last (1 - ratio) of the data.
            val_ratio : float
                Fraction of the data used for validation (checkpoint selection,
                early stopping, learning-rate schedule). It is taken from the end
                of the non-test data, so train = ratio - val_ratio. Set to 0 for
                no validation set.
            groups : array_like, optional
                One label per slice (for example a subject id). All slices that
                share a label are kept in the same split, so a subject is never in
                both training and test data.
            group_size : int, optional
                Shortcut for groups: every group_size consecutive slices form one
                group (for example the number of slices per volume).
        """

        self.mode = mode
        self.x, self.y = self.load_data(input_data, output_data)

        self.SIZE = self.x.shape[0]
        self.HEIGHT = self.x.shape[1]
        self.WIDTH = self.x.shape[2]
        self.CHANNELS_IN = self.x.shape[3]
        self.CHANNELS_OUT = self.y.shape[3]
        self.ratio = ratio
        self.val_ratio = val_ratio
        self.groups = _resolve_groups(self.SIZE, groups, group_size)
        self.scaler = scaler
        self.stats_faction = stats_faction
        self.dtype = self.x.dtype

        if verbose:
            print(f"Dataset: mode:{self.mode}, size:{self.SIZE} height:{self.HEIGHT} width:{self.WIDTH} cin:{self.CHANNELS_IN} cout:{self.CHANNELS_OUT} ratio:{self.ratio} dtype: {self.x.dtype}, {self.y.dtype}")

        self.generate()

    def __str__(self):
        return f'Dataset: mode:{self.mode}, size:{self.SIZE} height:{self.HEIGHT} width:{self.WIDTH} cin:{self.CHANNELS_IN} cout:{self.CHANNELS_OUT} ratio:{self.ratio}'

    def __repr__(self) -> str:
        return f'dataset.Dataset({self.mode})'

    def load_data(self, input_data=None, output_data=None):
        ''' Load, format and prepare data for dataset '''

        # Check if custom data is provided
        if input_data is not None:
            x = input_data

            if output_data is None and 'SyntheticBanding' not in self.mode:
                y = [] 
                for slice in range(x.shape[0]):
                    y.append(recon.gs_recon(x[slice,:,:,:], pc_axis=2))
                y = np.stack(y, axis = 0)
            else:
                y = output_data

        else:
            # Load default data if no custom data provided
            x, y = dataloader.load()

        if input_data is None or output_data is None:
            # Format data
            #print('Formatting data...')
            x, y = dataformatter.format_and_prepare_data(x, y, self.mode)
        else:
            #print('Info: Data all ready formated.')
            x, y = (input_data, output_data)

        return x, y

    def generate(self):
        ''' Generates training/validation/test datasets '''

        train_idx, val_idx, test_idx = split_indices(self.SIZE, self.ratio, self.val_ratio, self.groups)

        if self.scaler is not None:
            self.inputScaler = self.scaler
            self.outputScaler = self.scaler
        else:
            # Scaler statistics come from the training data only, so that no
            # information from the validation/test data is used for training.
            x_stats = _take(self.x, train_idx)
            y_stats = _take(self.y, train_idx)
            if self.mode == 'SyntheticBanding':
                # Use same scaler for input and output in SyntheticBanding mode
                combined_data = np.concatenate((x_stats, y_stats), axis=0).astype(self.dtype)
                self.inputScaler = StandardScaler(combined_data, self.stats_faction)
                self.outputScaler = self.inputScaler
                del combined_data
            else:
                self.inputScaler = StandardScaler(x_stats, self.stats_faction)
                self.outputScaler = StandardScaler(y_stats, self.stats_faction)
            del x_stats, y_stats

        # Setup data
        self.x = self.inputScaler.transform(self.x).astype(self.dtype)
        self.y = self.outputScaler.transform(self.y).astype(self.dtype)

        # Split data into training/validation/test sets
        self.x_train = _take(self.x, train_idx)
        self.y_train = _take(self.y, train_idx)
        self.x_val = _take(self.x, val_idx)
        self.y_val = _take(self.y, val_idx)
        self.x_test = _take(self.x, test_idx)
        self.y_test = _take(self.y, test_idx)
        self.train_indices = train_idx
        self.val_indices = val_idx
        self.test_indices = test_idx

        # Clear memory
        del self.x
        del self.y

    def next_batch(self, batch_size):
        ''' Retrieves next samples of training data '''
        length = self.x_train.shape[0]
        indices = np.random.randint(0, length, batch_size)
        return [self.x_train[indices], self.y_train[indices]]

    def plot(self):
        pass

    def histogram(self):
        ''' Plots histogram plots of input/output training data '''
        n_bins = 20
        dist1 = self.x_train.reshape(-1)
        dist2 = self.y_train.reshape(-1)

        fig, axs = plt.subplots(1, 2, sharey=True, tight_layout=True)

        axs[0].hist(dist1, bins=n_bins)
        axs[1].hist(dist2, bins=n_bins)

    def transform(self, data, type='input'):
        ''' Transforms data using datset settings. It formats and scales the data. 
            For input: It will format data, then scale. For output: It will inverse scale, then format to complex data '''

        if type == 'input':
            x, y = self.load_data(data)
            return self.inputScaler.transform(x)
        elif type == 'output':
            y = self.outputScaler.inverse_transform(data)
            y = dataformatter.real_imag_to_complex(y)
            return y
        
class StandardScaler:
    def __init__(self, data: np.ndarray, stats_faction : float = 1.0, mean = None, std = None):
        if mean is not None and std is not None:
            self.mean = mean
            self.std = std
            return
        
        if stats_faction == 1:
            self.mean = np.mean(data, dtype=np.float64)
            self.std = np.std(data, dtype=np.float64)
        else:
            size = max(1, int(data.shape[0] * stats_faction))
            indices = np.random.choice(data.shape[0], size=size, replace=False)
            self.mean = np.mean(data[indices], dtype=np.float64)
            self.std = np.std(data[indices], dtype=np.float64)

    
    def transform(self, data) -> np.ndarray:
        ''' Transforms data using mean/std statistics '''
        return (data - self.mean) / self.std

    def inverse_transform(self, data) -> np.ndarray:
        ''' Transforms data using mean/std statistics '''
        return data * self.std + self.mean


def _resolve_groups(size, groups=None, group_size=None):
    ''' Returns one group label per slice, or None if the data is not grouped '''
    if groups is not None and group_size is not None:
        raise ValueError('Use either groups or group_size, not both')
    if group_size is not None:
        if group_size < 1:
            raise ValueError('group_size must be at least 1')
        return np.arange(size) // int(group_size)
    if groups is not None:
        groups = np.asarray(groups)
        if groups.shape != (size,):
            raise ValueError(f'groups must have one label per slice: expected {size}, got {groups.shape}')
        return groups
    return None

def split_indices(size, ratio=0.8, val_ratio=0.1, groups=None):
    ''' Splits slice indices into training, validation and test indices.

        The data is split in order: training data first, then validation data,
        then test data, so the test data is always the last (1 - ratio) of the
        data. With groups, whole groups are assigned to a split.
    '''
    if not 0 < ratio <= 1:
        raise ValueError('ratio must be in (0, 1]')
    if not 0 <= val_ratio < ratio:
        raise ValueError('val_ratio must be at least 0 and smaller than ratio')

    if groups is None:
        test_start = int(ratio * size)
        val_start = min(int(round((ratio - val_ratio) * size)), test_start)
        if val_ratio > 0 and val_start == test_start and test_start > 1:
            val_start = test_start - 1
        indices = np.arange(size)
        return indices[:val_start], indices[val_start:test_start], indices[test_start:]

    # Group labels in order of first appearance
    _, first = np.unique(groups, return_index=True)
    labels = np.asarray(groups)[np.sort(first)]
    count = len(labels)
    n_test = int(round((1 - ratio) * count))
    n_val = int(round(val_ratio * count))
    if ratio < 1 and n_test == 0:
        n_test = 1
    if val_ratio > 0 and n_val == 0:
        n_val = 1
    n_train = count - n_test - n_val
    if n_train < 1:
        raise ValueError(f'Not enough groups ({count}) for a training, validation ({n_val}) and test ({n_test}) split')

    def members(group_labels):
        return np.flatnonzero(np.isin(groups, group_labels))

    return members(labels[:n_train]), members(labels[n_train:n_train + n_val]), members(labels[n_train + n_val:])

def _take(data, indices):
    ''' Selects slices from data. Uses a view (no copy) when the indices are a contiguous range '''
    if len(indices) == 0:
        return data[0:0]
    if len(indices) == indices[-1] - indices[0] + 1 and np.all(np.diff(indices) == 1):
        return data[indices[0]:indices[-1] + 1]
    return data[indices]
