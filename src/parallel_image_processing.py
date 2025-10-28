import numpy as np
from scipy.signal import convolve2d
import matplotlib.pyplot as plt
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import os

def load_image(image_path):
    """Load an image and convert to grayscale."""
    img = plt.imread(image_path)
    if img.ndim == 3:  # Convert to grayscale if RGB
        img = np.mean(img, axis=2)
    return img.astype(np.float32)

def save_image(img, output_path):
    """Save the processed image."""
    plt.imsave(output_path, img, cmap='gray')

def gaussian_kernel(size=5, sigma=1.0):
    """Create a Gaussian kernel for blurring."""
    ax = np.linspace(-(size // 2), size // 2, size)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-0.5 * (xx**2 + yy**2) / sigma**2)
    return kernel / np.sum(kernel)

def apply_blur_sequential(image, kernel):
    """Sequential Gaussian blur using 2D convolution."""
    return convolve2d(image, kernel, mode='same', boundary='symm')

def apply_blur_parallel(image, kernel, num_chunks=4):
    """Parallel Gaussian blur: Divide image into horizontal chunks."""
    rows, cols = image.shape
    chunk_size = rows // num_chunks
    chunks = []
    for i in range(num_chunks):
        start = i * chunk_size
        end = start + chunk_size if i < num_chunks - 1 else rows
        pad = kernel.shape[0] // 2
        chunk_start = max(0, start - pad)
        chunk_end = min(rows, end + pad)
        chunks.append((image[chunk_start:chunk_end, :], start - chunk_start, end - chunk_start))

    def process_chunk(chunk_data):
        chunk_img, rel_start, rel_end = chunk_data
        blurred_chunk = convolve2d(chunk_img, kernel, mode='same', boundary='symm')
        return blurred_chunk[rel_start:rel_end, :]

    with ThreadPoolExecutor(max_workers=num_chunks) as executor:
        futures = [executor.submit(process_chunk, chunk) for chunk in chunks]
        results = [future.result() for future in as_completed(futures)]

    return np.vstack(results)

def main(image_path):
    image = load_image(image_path)
    kernel = gaussian_kernel(size=5, sigma=1.5)

    # Sequential version
    start_time = time.time()
    sequential_blur = apply_blur_sequential(image, kernel)
    seq_time = time.time() - start_time
    save_image(sequential_blur, '../images/sequential_blur.png')  # Fixed path
    print(f"Sequential blur time: {seq_time:.4f} seconds")

    # Parallel version
    start_time = time.time()
    parallel_blur = apply_blur_parallel(image, kernel, num_chunks=4)
    par_time = time.time() - start_time
    save_image(parallel_blur, '../images/parallel_blur.png')  # Fixed path
    print(f"Parallel blur time: {par_time:.4f} seconds")
    print(f"Speedup: {seq_time / par_time:.2f}x")

    # Optional visualization
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    axs[0].imshow(image, cmap='gray'); axs[0].set_title('Original')
    axs[1].imshow(sequential_blur, cmap='gray'); axs[1].set_title('Sequential Blur')
    axs[2].imshow(parallel_blur, cmap='gray'); axs[2].set_title('Parallel Blur')
    plt.show()

if __name__ == "__main__":
    image_path = "../images/test_image.png" 
    if not os.path.exists(image_path):
        print(f"Please provide a valid image path: {image_path}")
    else:
        main(image_path)