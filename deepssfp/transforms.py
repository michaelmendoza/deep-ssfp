import numpy as np

def ifft(x):
    return np.fft.ifft2(np.fft.fftshift(x, axes=(1,2)), axes=(1,2))

def from_complex_to_pairs(complex_image):
    """Convert complex array to real/imaginary channels.
    
    Parameters
    ----------
    complex_image : np.ndarray
        Complex array with shape [..., n]
        
    Returns
    -------
    np.ndarray
        Image with real and imaginary channels with shape [..., 2*n]
    """
    
    if len(complex_image.shape) == 3:
        complex_image = complex_image[..., np.newaxis]

    # Get the shape of the input array
    input_shape = complex_image.shape
    
    # Calculate the output shape by doubling the last dimension
    output_shape = input_shape[:-1] + (input_shape[-1] * 2,)
    
    # Create a new array with doubled last dimension
    result = np.zeros(output_shape, dtype=float)
    
    # Fill in the real and imaginary components for each channel
    for i in range(input_shape[-1]):
        result[..., 2*i] = np.real(complex_image[..., i])
        result[..., 2*i+1] = np.imag(complex_image[..., i])
    
    return result

def from_pairs_to_complex(image):
    """Convert real/imaginary channels to complex array.
    
    Parameters
    ----------
    image : np.ndarray
        Image with real and imaginary channels with shape [..., 2*n]
        
    Returns
    -------
    np.ndarray
        Complex array with shape [..., n]
    """

    if image.shape[-1] < 2:
        # If there's only one channel, use it as magnitude
        return image[..., 0]
    
    if image.shape[-1] == 2:
        # If there are one channel pairs, use the first pair
        return image[..., 0] + 1j * image[..., 1]

    # Ensure the last dimension is even
    if image.shape[-1] % 2 != 0:
        raise ValueError("Last dimension must be even to represent pairs of real/imaginary components")
    
    # Calculate the output shape by halving the last dimension
    output_shape = image.shape[:-1] + (image.shape[-1] // 2,)
    
    # Create the complex array
    result = np.zeros(output_shape, dtype=complex)
    
    # Fill in the complex values by combining real and imaginary parts
    for i in range(output_shape[-1]):
        result[..., i] = image[..., 2*i] + 1j * image[..., 2*i+1]
    
    return result

def combine_synthetic_banding_datasets(x, y):
    """Combines datasets from SyntheticBanding experiments.
    
    Parameters
    ----------
    x : np.ndarray
        Input data with shape [slices, height, width, channels]
    y : np.ndarray
        Target data with shape [slices, height, width, channels]
        
    Returns
    -------
    np.ndarray
        Combined data with shape [slices, height, width, channels * 2], with
        the phase cycles of x and y interleaved (x0, y0, x1, y1, ...)
    """
    if x.shape != y.shape:
        raise ValueError(f"x and y must have the same shape, got {x.shape} and {y.shape}")

    # Phase cycles alternate between x and y: x0, y0, x1, y1, ...
    # Real data holds each phase cycle as a real/imaginary pair of channels.
    step = 2 if np.isrealobj(x) and np.isrealobj(y) else 1
    result = np.zeros(x.shape[:-1] + (x.shape[-1] * 2,), dtype=float if step == 2 else complex)
    for i in range(x.shape[-1] // step):
        result[..., 2 * i * step:(2 * i + 1) * step] = x[..., i * step:(i + 1) * step]
        result[..., (2 * i + 1) * step:(2 * i + 2) * step] = y[..., i * step:(i + 1) * step]

    return result
