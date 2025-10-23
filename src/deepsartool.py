import torch
import rasterio
import rioxarray as rxr
import numpy as np
import os
from joblib import Parallel, delayed
import glob
# Import the new model file
import hybrid_flood_model 
import model_resnet_50
import model_max_vision_transformer
import model_swin_transformer
from tqdm import tqdm
import itertools
import ssl
import gc
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.patches import Patch
ssl._create_default_https_context = ssl._unverified_context

class DeepSAR():
    # Replaced 'date' with 'dates_list'
    def __init__(self, path, geometry, dates_list):
        self.path = path
        self.geometry = geometry
        self.dates_list = dates_list  # This is now a sequence of dates
        self.T = len(dates_list)     # Store the sequence length
        # Define expected total channels (S1:2, S2:6, Ancillary:7 = 15)
        self.C = 15 
    

    def gpu_check(self):
        gpus = torch.cuda.device_count()
        if gpus > 0:
            print(gpus, "Physical GPUs,")
            for i in range(gpus):
                print("GPU", i, torch.cuda.get_device_name(i))
            return 'cuda'
        else:
            print('GPU not found')
        return 'cpu'

    def setup(self):
        return self.gpu_check()

    def emptyDirectory(self, dirPath, ext="*", verbose=True):
        allFiles = glob.glob(dirPath + "/" + ext)
        if verbose:
            print(str(len(allFiles)) + " files found in " + dirPath + " --> Will be deleted.")
        for f in allFiles:
            os.remove(f)

    def createDirectory(self, dirPath=os.path.expanduser('~/Downloads/SAR_flood'), emptyExistingFiles=False, verbose=True):
        if not os.path.isdir(dirPath):
            os.makedirs(dirPath)
            if verbose:
                print("Folder not found!!!   " + dirPath + " created.")
                print('------Folder Creation Done!!!--------')
        else:
            print('%s --> Folder exists!!!' % dirPath)
            print('------------------Using existing folder!!!-----------------')
            if emptyExistingFiles:
                self.emptyDirectory(dirPath, verbose=verbose)
        return dirPath

    def _load_time_step_data(self, date):
        """Loads and processes the multi-channel data for a single date."""
        # Assuming your file naming convention combines S1, S2, DEM, and Hydro data
        # Example filename: s1_s2_ancillary_2023-07-09.tif
        file_path = os.path.join(self.path, f's1_s2_ancillary_{date}.tif')
        
        try:
            # Use rasterio to load the multi-band file
            with rasterio.open(file_path) as src:
                data = src.read()
                # Ensure data has the correct number of channels (C, H, W)
                if data.shape[0] != self.C:
                    print(f"Warning: Date {date} has {data.shape[0]} channels, expected {self.C}. Skipping.")
                    return None
                
                # Convert to PyTorch tensor and normalize (Normalization depends on your specific data range)
                tensor = torch.from_numpy(data).float() 
                # Basic normalization example (you might need band-specific normalization)
                tensor = (tensor - tensor.mean()) / (tensor.std() + 1e-6)
                
                return tensor
        except Exception as e:
            print(f"Error loading file for date {date}: {e}")
            return None


    # --- MODIFICATION: The main data preparation function must return sequences ---
    def data_prep(self):
        # The output list will contain tensors for each date in the sequence
        data_sequence_list = []
        
        # Load and process data for each date in the sequence
        for date in tqdm(self.dates_list, desc="Loading Time Series Data"):
            data_t = self._load_time_step_data(date)
            if data_t is not None:
                data_sequence_list.append(data_t)
        
        if not data_sequence_list:
            raise FileNotFoundError("No valid data files found for the provided dates list.")
            
        # Stack the list of (C, H, W) tensors into a sequence (T, C, H, W)
        data_sequence = torch.stack(data_sequence_list, dim=0)
        
        # Add a batch dimension: (1, T, C, H, W)
        data_sequence = data_sequence.unsqueeze(0) 

        print(f"Loaded sequence of shape: {data_sequence.shape}")
        
        return data_sequence


    # --- MODIFICATION: Update create_multi_model_probability to accept a sequence model ---
    def create_multi_model_probability(self, tiff, individual_prob, download, batch_size=4):
        
        device = self.setup()
        
        # Load the sequence data: (1, T, C, H, W)
        X_sequence = self.data_prep().to(device) 

        # The core change: load the SpatioTemporalFloodModel
        model_names = ['SpatioTemporalFloodModel']
        models = {}

        print("Loading Spatio-Temporal Model...")
        # Note: The model is always instantiated with T=3 and C=15
        model = hybrid_flood_model.SpatioTemporalFloodModel(time_steps=self.T, total_input_channels=self.C).to(device)

        # You need to load pre-trained weights here. Assuming they are named 'best_st_model.pth'
        try:
            model.load_state_dict(torch.load(os.path.join(self.path, 'best_st_model.pth'), map_location=device))
            model.eval()
            models['SpatioTemporalFloodModel'] = model
        except FileNotFoundError:
            print("WARNING: Could not find 'best_st_model.pth'. Model will run untrained.")
            models['SpatioTemporalFloodModel'] = model

        # Run inference using the sequence input
        all_prob = []
        with torch.no_grad():
            # For simplicity, we process the whole sequence in one batch (batch_size=1 here)
            # If batching is needed, the DataLoader logic needs to be fully refactored, 
            # but for a single-area flood map, this is sufficient.
            
            # The model is built to handle the (B, T, C, H, W) input
            pred_logits = model(X_sequence) 
            
            # Apply softmax to get probabilities (B, 2, H, W)
            probabilities = torch.softmax(pred_logits, dim=1)
            # Get only the flood probability channel (B, 1, H, W)
            flood_prob = probabilities[:, 1, :, :].cpu().numpy()
            
            all_prob.append(flood_prob[0]) # Since batch size is 1

        # Calculate the final combined probability map (trivial here as there's only one model)
        final_prob = all_prob[0] 
        self.final_prob = final_prob
        
        return final_prob
    
    # ✅ Use local files instead of downloading from GEE
    def gee_files(self, download=True):
        name = 'local_files' + '_' + '_'.join([str(elem) for elem in self.geometry])
        file_path = self.createDirectory(os.path.join(self.path, name))

        s1_file_name = os.path.join(file_path, 's1.tif')
        dem_file_name = os.path.join(file_path, 'dem.tif')
        slope_file_name = os.path.join(file_path, 'slope.tif')
        jrc_file_name = os.path.join(file_path, 'jrc.tif')
        hand_file_name = os.path.join(file_path, 'hand.tif')

        # Ensure all files exist
        for f in [s1_file_name, dem_file_name, slope_file_name, jrc_file_name, hand_file_name]:
            if not os.path.exists(f):
                raise FileNotFoundError(f"{f} not found. Please put your local files here.")

        return s1_file_name, dem_file_name, slope_file_name, jrc_file_name, hand_file_name

    def create_data(self, download=True):
        features = []
        images = []
        s1, dem, slope, jrc, hand = self.gee_files(download)
        
        with rasterio.open(s1) as img:
            ar = np.float32(np.clip(img.read(1), -35, 0)/-35)
            ar[np.isnan(ar)] = 0
            images.append(ar)
            ar = np.float32(np.clip(img.read(2), -42, -5)/-42)
            ar[np.isnan(ar)] = 0
            images.append(ar)

        with rasterio.open(jrc) as img:
            ar = np.array(np.float32(np.clip(img.read(1), 0, 12)/12))
            ar[np.isnan(ar)] = 0
            images.append(ar)

        with rasterio.open(dem) as img:
            ar = np.array(np.float32(np.clip(img.read(1), 0, 250)/250))
            ar[np.isnan(ar)] = 0
            images.append(ar)

        with rasterio.open(slope) as img:
            ar = np.array(np.float32(np.clip(img.read(1), 0, 5)/5))
            ar[np.isnan(ar)] = 0
            images.append(ar)

        with rasterio.open(hand) as img:
            ar = np.array(np.float32(np.clip(img.read(1), 0, 1000)/1000))
            ar[np.isnan(ar)] = 0
            images.append(ar)

        features.append(np.stack(images, axis=-1))
        dl_files = np.array(features)
        return dl_files[0], s1

    # Rest of your functions remain mostly the same
    # sliding_window, count_sliding_window, grouper, load_models,
    # create_model_probability, create_multi_model_probability,
    # input_visualization, plot_output

    # ✅ Update input_visualization to use local files
    def input_visualization(self):
        s1, dem, slope, jrc, hand = self.gee_files(download=False)

        water_cm = LinearSegmentedColormap.from_list('cm', ['#FFFFFF','#0000FF'], N=2)

        file = rxr.open_rasterio(s1)
        jrc = rxr.open_rasterio(jrc)
        dem = rxr.open_rasterio(dem)
        slope = rxr.open_rasterio(slope)
        hand = rxr.open_rasterio(hand)

        fig, ax = plt.subplots(1,6,figsize=(24,8))
        cmap = plt.get_cmap('Greys_r', 20)

        for idx, arr, vmin, vmax in zip(range(2), [file[0], file[1]], [-22,-30], [-5,0]):
            im = ax[idx].imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax)
            divider = make_axes_locatable(ax[idx])
            cax = divider.new_vertical(size="4%", pad=0.2, pack_start=True)
            ax[idx].figure.add_axes(cax)
            ax[idx].set_xticks([])
            ax[idx].set_yticks([])
            ax[idx].figure.colorbar(im, cax=cax, orientation='horizontal')

        # DEM, Slope, JRC, HAND
        others = [(dem[0], 'terrain', 0, 40), (slope[0], None, 0, 10), (jrc[0], water_cm, None, None), (hand[0], None, 0, 20)]
        for i, (arr, cmap_i, vmin, vmax) in enumerate(others, start=2):
            im = ax[i].imshow(arr, cmap=cmap_i, vmin=vmin, vmax=vmax)
            divider = make_axes_locatable(ax[i])
            cax = divider.new_vertical(size="4%", pad=0.2, pack_start=True)
            ax[i].figure.add_axes(cax)
            ax[i].set_xticks([])
            ax[i].set_yticks([])
        plt.tight_layout()
        plt.show()
