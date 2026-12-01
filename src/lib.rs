use std::fs::File;
use std::io::BufReader;

use ::e57::{CartesianCoordinate, E57Reader};
use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray2};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

// Keep these docs in sync with e57.pyi.
/// Point data read by read_points. Not constructible directly.
#[pyclass]
pub struct E57 {
    /// Cartesian coordinates of the valid points, shape (n, 3).
    #[pyo3(get)]
    pub points: Py<PyArray2<f64>>,
    /// RGB colour in [0, 1], shape (n, 3).
    ///
    /// Scans without colour but with intensity get greyscale from intensity.
    /// Shape (0, 3) if any scan has neither.
    #[pyo3(get)]
    pub color: Py<PyArray2<f32>>,
    /// Intensity, shape (n, 1). Shape (0, 1) if any scan lacks it.
    #[pyo3(get)]
    pub intensity: Py<PyArray2<f32>>,
}

/// Extracts the xml contents from an e57 file.
///
/// Raises:
///     OSError: The file can't be opened.
///     RuntimeError: The file isn't a readable E57 file.
///     UnicodeDecodeError: The XML section isn't valid UTF-8.
#[pyfunction]
fn raw_xml(filepath: &str) -> PyResult<String> {
    let file = File::open(filepath)?;
    let reader = BufReader::new(file);
    let xml = E57Reader::raw_xml(reader);
    let xml = match &xml {
        Ok(_) => xml,
        Err(e) => {
            return Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                e.to_string(),
            ));
        }
    };
    let xml_string = String::from_utf8(xml.unwrap())?;
    Ok(xml_string)
}

/// Extracts the point data from an e57 file.
///
/// Raises:
///     RuntimeError: The file can't be opened or isn't a readable E57 file.
#[pyfunction]
unsafe fn read_points(py: Python<'_>, filepath: &str) -> PyResult<E57> {
    let file = E57Reader::from_file(filepath);
    let mut file = match file {
        Ok(file) => file,
        Err(e) => {
            return Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                e.to_string(),
            ));
        }
    };
    let pointclouds = file.pointclouds();
    // Reserve for every record in every scan up front, so multi-scan files
    // don't reallocate (and copy) the buffers as later scans are read.
    let records: usize = pointclouds.iter().map(|pc| pc.records as usize).sum();
    let any_intensity = pointclouds.iter().any(|pc| pc.has_intensity());
    // intensity_to_color(true) below fills colour from intensity when a scan has no colour.
    let any_color = any_intensity || pointclouds.iter().any(|pc| pc.has_color());
    let mut point_vec = Vec::with_capacity(records * 3);
    let mut color_vec = Vec::with_capacity(if any_color { records * 3 } else { 0 });
    let mut intensity_vec = Vec::with_capacity(if any_intensity { records } else { 0 });
    let mut nrows = 0;
    for pointcloud in pointclouds {
        let mut iter = file
            .pointcloud_simple(&pointcloud)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        iter.spherical_to_cartesian(true);
        iter.cartesian_to_spherical(false);
        iter.intensity_to_color(true);
        iter.normalize_intensity(false);
        iter.apply_pose(true);

        for p in iter {
            let p = p.map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            // Invalid points are skipped entirely, so colour and intensity
            // stay row-aligned with the points that are kept.
            let CartesianCoordinate::Valid { x, y, z } = p.cartesian else {
                continue;
            };
            point_vec.extend([x, y, z]);
            nrows += 1;
            if let Some(color) = p.color {
                color_vec.extend([color.red, color.green, color.blue])
            }
            if let Some(intensity) = p.intensity {
                intensity_vec.push(intensity);
            }
        }
    }
    let n_points = point_vec.len() / 3;
    let n_colors = color_vec.len() / 3;
    let n_intensities = intensity_vec.len();
    let mut e57 = E57 {
        points: Array2::from_shape_vec((nrows, 3), point_vec)
            .unwrap()
            .into_pyarray(py)
            .unbind(),
        color: Array2::<f32>::zeros((0, 3)).into_pyarray(py).unbind(),
        intensity: Array2::<f32>::zeros((0, 1)).into_pyarray(py).unbind(),
    };
    if n_colors == n_points {
        e57.color = Array2::from_shape_vec((nrows, 3), color_vec)
            .unwrap()
            .into_pyarray(py)
            .unbind();
    }
    if n_intensities == n_points {
        e57.intensity = Array2::from_shape_vec((nrows, 1), intensity_vec)
            .unwrap()
            .into_pyarray(py)
            .unbind();
    }
    Ok(e57)
}

/// e57 pointcloud file reading.
#[pymodule]
fn e57(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<E57>()?;
    m.add_function(wrap_pyfunction!(raw_xml, m)?)?;
    m.add_function(wrap_pyfunction!(read_points, m)?)?;
    Ok(())
}
