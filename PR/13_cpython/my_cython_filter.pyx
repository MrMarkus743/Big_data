# cython: language_level=3
import numpy as np
cimport numpy as cnp
cnp.import_array()

ctypedef cnp.float32_t FLOAT_t

def darken_naive(float[:, :, :] image, float[:, :] darken_filter):
    cdef int nrows = image.shape[0]
    cdef int ncols = image.shape[1]
    cdef int row, col
    cdef float pixel_r, pixel_g, pixel_b, mean, dark_pixel
    cdef cnp.ndarray[cnp.uint8_t, ndim=2] dark_image = np.empty(
        (nrows, ncols), dtype=np.uint8
    )

    for row in range(nrows):
        for col in range(ncols):
            pixel_r = image[row, col, 0]
            pixel_g = image[row, col, 1]
            pixel_b = image[row, col, 2]
            mean = (pixel_r + pixel_g + pixel_b) / 3.0
            dark_pixel = darken_filter[row, col]
            dark_image[row, col] = <cnp.uint8_t>(
                mean * (255.0 - dark_pixel) / 255.0
            )

    return dark_image


def darken_annotated(
    cnp.ndarray[cnp.uint8_t, ndim=3] image,
    cnp.ndarray[cnp.uint8_t, ndim=2] darken_filter
):
    cdef int nrows = image.shape[0]
    cdef int ncols = image.shape[1]
    cdef int row, col
    cdef int mean
    cdef cnp.uint8_t dark_pixel
    cdef cnp.ndarray[cnp.uint8_t, ndim=2] dark_image = np.empty(
        (nrows, ncols), dtype=np.uint8
    )

    for row in range(nrows):
        for col in range(ncols):
            mean = (
                <int>image[row, col, 0]
                + <int>image[row, col, 1]
                + <int>image[row, col, 2]
            ) // 3
            dark_pixel = darken_filter[row, col]
            dark_image[row, col] = <cnp.uint8_t>(
                mean * (255 - dark_pixel) // 255
            )

    return dark_image
