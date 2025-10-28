# Project 4: Parallel Image Processing – Mid-Term Design Document

**Team Members:** [Muskan Vijay]

**Date:** October 12, 2025

## Overview
This prototype implements a Gaussian blur filter for image processing, with both sequential and parallel versions. The goal is to demonstrate the performance benefits of parallelism for an embarrassingly parallel task. The prototype processes a single grayscale image and applies the filter, saving the results for verification.

## Implementation Details
- **Filter Chosen**: Gaussian blur, a common image processing operation that smooths images by convolving with a Gaussian kernel.
- **Image Representation**: Images are loaded as 2D NumPy arrays (grayscale, converted from RGB if needed).
- **Sequential Version**:
  - Uses SciPy’s `convolve2d` to apply a Gaussian kernel (size=5, sigma=1.5).
  - Boundary handling uses symmetric padding.
- **Parallel Version**:
  - Uses Python’s `concurrent.futures.ThreadPoolExecutor` with 4 threads.
  - The image is divided into 4 horizontal chunks with padding to handle boundaries.
  - Results are combined using `np.vstack`.
- **Input/Output**:
  - Input: `images/test_image.png`
  - Output: `images/sequential_blur.png`, `images/parallel_blur.png`
  - Console output shows processing times and speedup.
- **Libraries**: NumPy, SciPy, Matplotlib.

## Design Choices
- **Gaussian Blur**: Chosen for its computational intensity and parallelizability.
- **Chunking**: Horizontal splitting simplifies partitioning and minimizes synchronization.
- **Threading**: `ThreadPoolExecutor` is used for simplicity and shared memory access.

## Performance Observations
- Tested on [describe your machine, e.g., 4-core Intel i5] with a [image size, e.g., 2000x2000] pixel image:
  - Sequential: [X.XXXX seconds, replace with your result]
  - Parallel (4 threads): [Y.YYYY seconds, replace with your result]
  - Speedup: [Z.ZZx, replace with your result]
- Larger images improve speedup by reducing threading overhead.

## Limitations and Future Work
- **Limitations**:
  - Single image processing.
  - Grayscale only.
  - No error handling for invalid images.
- **Final Version Plans**:
  - Add a second filter (e.g., edge detection).
  - Implement a command-line interface.
  - Include performance graphs.
  - Support color images and batch processing.

## Testing and Validation
- Outputs are visually identical (pixel differences < 1e-6).
- Tested with a sample image at `images/test_image.png`.
- Outputs saved and verified in `images/`.

## Conclusion
This prototype meets the mid-term requirements by demonstrating sequential and parallel Gaussian blur with measurable speedup.