from pathlib import Path
import argparse
import json
import rasterio
from rasterio.warp import reproject, Resampling
import numpy as np
from rasterio.merge import merge
from rasterio.io import MemoryFile
import os

def resample_raster(input_path, output_path, resolution, method=Resampling.average):
    """
    Resample a raster to a specific resolution
    
    Args:
        input_path (str): Path to the input raster file.
        output_path (str): Path to the output raster file.
        resolution (float): Target resolution (e.g., 300 meters).
        method (rasterio.warp.Resampling, optional): 
            Resampling method to use. Default is `Resampling.average`. 
            Other options include `Resampling.nearest`, `Resampling.bilinear`, 
            `Resampling.cubic`, `Resampling.min`, `Resampling.max`, etc.
            
    Returns:
        None. Writes output to file.
    """
    with rasterio.open(input_path) as src:
        dst_transform, dst_width, dst_height = rasterio.warp.calculate_default_transform(
            src.crs,  
            src.crs,  
            src.width,
            src.height,
            *src.bounds,
            resolution=resolution
        )
        
        destination = np.empty((src.count, dst_height, dst_width), dtype=src.dtypes[0])

        reproject(
            source=rasterio.band(src, 1), 
            destination=destination[0],
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=dst_transform,
            dst_crs=src.crs, 
            resampling=method,
            num_threads=2 
        )
        
        # Write to a new file
        with rasterio.open(
            output_path,
            'w',
            driver='GTiff',
            height=dst_height,
            width=dst_width,
            count=src.count,
            dtype=destination.dtype,
            crs=src.crs,
            transform=dst_transform,
            compress='lzw'
        ) as dst:
            dst.write(destination)



def stack_rasters(input_paths, output_path):
    """
    Stack multiple raster layers into a single multi-band image.

    Args:
        input_paths (list[str]): List of file paths to the input raster layers to be stacked.
        output_path (str): Path to the output multi-band raster file.

    Returns:
        None. The function writes the stacked multi-band raster to the specified output file.
    """
    rasters = [rasterio.open(path) for path in input_paths]
    
    crs = rasters[0].crs
    transform = rasters[0].transform
    width = rasters[0].width
    height = rasters[0].height
    
    for raster in rasters:
        if raster.crs != crs:
            raise ValueError(f"CRS mismatch: {raster.name} has CRS {raster.crs}, expected {crs}.")
        if raster.width != width or raster.height != height:
            raise ValueError(f"Dimension mismatch: {raster.name} has dimensions {raster.width}x{raster.height}, expected {width}x{height}.")
    
    stacked_data = []
    for raster in rasters:
        stacked_data.append(raster.read(1))  # Read the first band of each raster
    
    stacked_data = np.stack(stacked_data, axis=0)
    
    with rasterio.open(
        output_path,
        'w',
        driver='GTiff',
        height=height,
        width=width,
        count=len(stacked_data),  # Number of bands
        dtype=stacked_data.dtype,
        crs=crs,
        transform=transform,
        compress='lzw'  # Apply compression
    ) as dst:
        for band_index in range(len(stacked_data)):
            dst.write(stacked_data[band_index], band_index + 1)  # Bands are 1-indexed in Rasterio

    # Close all input rasters
    for raster in rasters:
        raster.close()

def main(config):
    # Retrieve the flood raster path from the configuration
    flood_raster_path = config['flood_raster_path']

    # Ensure the flood_raster_path is a valid directory
    flood_raster_dir = Path(flood_raster_path)
    if not flood_raster_dir.is_dir():
        raise ValueError(f"The specified flood raster path '{flood_raster_path}' is not a valid directory.")

    # Iterate through files in the flood raster directory
    for file_name in os.listdir(flood_raster_dir):
        # Construct the full path to the input raster file
        input_raster_path = flood_raster_dir / file_name

        # Ensure the file is not a directory before proceeding
        if input_raster_path.is_file() and input_raster_path.suffix.lower() == '.tif' and file_name[:2] != '._':
            # Extract the file name without the extension
            filename = input_raster_path.stem

            # Get the parent directory of the input raster file
            parent_dir = input_raster_path.parent

            # Create a 'resampled' subdirectory within the parent directory
            sub_dir = parent_dir / "resampled"
            sub_dir.mkdir(parents=True, exist_ok=True)

            # (Optional) Print debug information
            print(f"Processed file: {file_name}")
            print(f"Resampled directory created: {sub_dir}")

            average_raster = f"{sub_dir / filename}_average.tif"
            max_raster = f"{sub_dir / filename}_max.tif"
            min_raster = f"{sub_dir / filename}_min.tif"
            output_multiband = f"{sub_dir / filename}_multi.tif"

    # Operation
            resample_raster(input_raster_path, average_raster, resolution=100, method=Resampling.average)
            resample_raster(input_raster_path, max_raster, resolution=100, method=Resampling.max)
            resample_raster(input_raster_path, min_raster, resolution=100, method=Resampling.min)

            stack_rasters([average_raster, max_raster, min_raster], output_multiband)


if __name__ == '__main__':
    with open("config.json", 'r') as f:
        config = json.load(f)
    main(config)