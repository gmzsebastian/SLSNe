from ..utils import (define_filters, get_cenwave, quick_cenwave_zeropoint,
                     check_filters, plot_colors, get_lc, calc_flux_lum,
                     absmag_to_flambda, make_snana)
from astropy.table import Table
import os
import pytest
import numpy as np
from astropy import units as u


@pytest.fixture
def data_dir():
    # Get directory with reference data
    current_file_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(current_file_dir, '..', 'ref_data')


def test_define_filters_first_row(data_dir):

    # Call the function
    result = define_filters(data_dir)

    # Check that the result is a Table
    assert isinstance(result, Table)

    # Read the input filters
    filters_in = Table.read(f'{data_dir}/filter_reference.txt', format='ascii')

    # Check that the ZTF filter is in the output table and is exactly 3
    ZTF = filters_in[filters_in['Instrument'] == 'ZTF']
    assert len(ZTF) == 3

    # Check that all the values for 'Instrument' in filters_in are in the resulting table
    for i in filters_in['Instrument']:
        assert i in result['Instrument']

    # Make sure there are no instances for the word 'Generic' in the resulting table
    assert 'Generic' not in list(result['Cenwave'])
    assert 'Generic' not in list(result['Zeropoint'])


def test_get_cenwave_swift_filter():
    cenwave, zeropoint = get_cenwave('swift_UVW1', system='AB', return_zp=True, verbose=False)
    assert cenwave == 2681.67
    assert zeropoint == 3631.0


def test_get_cenwave_non_swift_filter():
    cenwave = get_cenwave('g', instrument='ZTF', return_zp=False, verbose=False)
    assert cenwave == 4746.48


def test_get_cenwave_generic_filter():
    cenwave, zeropoint = get_cenwave('z', return_zp=True, system='Vega', verbose=False)
    assert cenwave == 8922.78
    assert zeropoint == 2238.99


def test_get_cenwave_unknown_filter():
    with pytest.raises(KeyError):
        get_cenwave('potato', verbose=False)


def test_get_cenwave_unknown_system():
    with pytest.raises(KeyError):
        get_cenwave('g', system='penguin', return_zp=True, verbose=False)


# Create a mock phot table
names = ['Telescope', 'Instrument', 'System', 'Filter']
data = [['Swift', 'P48', 'Generic'],
        ['UVOT', 'ZTF', 'Generic'],
        ['Vega', 'AB', 'AB'],
        ['UVW1', 'g', 'r']]
phot = Table(data, names=names)


def test_quick_cenwave_zeropoint():
    cenwaves, zeropoints = quick_cenwave_zeropoint(phot)
    assert np.all(cenwaves == np.array([2681.67, 4746.48, 6141.12]))
    assert np.all(zeropoints == np.array([921.0, 3631.0, 3631.0]))


def test_quick_cenwave_zeropoint_missing_column():
    phot_missing_column = phot.copy()
    phot_missing_column.remove_column('Telescope')
    with pytest.raises(KeyError):
        quick_cenwave_zeropoint(phot_missing_column)


def test_check_filters(capsys):
    # This should pass without raising an exception
    # and without printing anything
    check_filters(phot)
    captured = capsys.readouterr()
    assert captured.out == ""


def test_check_filters_missing_column():
    # Remove the 'Telescope' column
    phot_missing_column = phot.copy()
    phot_missing_column.remove_column('Telescope')
    with pytest.raises(KeyError):
        check_filters(phot_missing_column)


def test_check_filters_prints_something(capsys):
    # Add a row with a filter that is not in the reference data
    phot.add_row(['pink', 'penguin', 'AB', 'g'])
    check_filters(phot)
    captured = capsys.readouterr()
    assert captured.out != ""


def test_plot_colors_known_band():
    assert plot_colors('u') == 'navy'
    assert plot_colors('r') == 'r'
    assert plot_colors('i') == 'maroon'


def test_plot_colors_swift():
    color = plot_colors('UVW1')
    assert isinstance(color, np.ndarray)
    assert color.shape == (4,)
    assert all(isinstance(num, (int, float)) for num in color)


def test_plot_colors_unknown_band():
    assert plot_colors('potato') == 'k'


def test_get_lc():
    # Call the function with a test object name
    phot = get_lc('2018lfe')

    # Check that the returned table is correct
    assert isinstance(phot, Table)
    assert len(phot) >= 1
    assert 'MJD' in phot.colnames


def test_calc_flux_lum():
    # Create a mock photometry table
    phot = Table({
        'Mag': [-20.0],
        'zeropoint': [3631.0],
        'cenwave': [5500.0]
    })

    # Call the function with the mock photometry table and a test redshift
    F_lambda, L_lambda = calc_flux_lum(phot, 0.5)

    # Check that the returned flux and luminosity are correct
    assert isinstance(F_lambda, u.Quantity)
    assert isinstance(L_lambda, u.Quantity)
    assert np.isclose(F_lambda.value[0], 0.359850, rtol=1e-5)
    assert np.isclose(L_lambda.value[0], 5.505261e+56, rtol=1e-5)


def test_absmag_to_flambda():
    result = absmag_to_flambda(-20.0, 5500.0)
    expected = 10 ** (-0.4 * (-20.0 + 48.6)) * 2.99792458e18 / 5500.0 ** 2
    assert np.isclose(result, expected)


def _snana_rows(path, prefix):
    return [
        line.split()[1:] for line in path.read_text().splitlines()
        if line.startswith(prefix)
    ]


def test_make_snana_peak_photometry_is_one_file(tmp_path):
    output_dir = tmp_path / 'peak_phot'
    data_path = make_snana(
        output_dir=output_dir,
        phase_range=(-2, 2),
        wavelength_range=(3000, 5000),
        verbose=False,
    )

    data_path = output_dir / os.path.basename(data_path)
    text = data_path.read_text()
    observations = _snana_rows(data_path, 'OBS:')
    assert os.path.basename(data_path) == 'slsne_peak_phot.dat'
    assert not (output_dir / 'SED.INFO').exists()
    assert 'NVAR: 7' in text
    assert 'VARLIST: MJD FLT FIELD FLUXCAL FLUXCALERR MAG MAGERR' in text
    assert 'END_PHOTOMETRY:' in text
    assert len(observations) > 0
    assert all(float(row[3]) > 0 for row in observations)


def test_make_snana_object_defaults_to_observed_photometry(tmp_path, data_dir):
    output_dir = tmp_path / '2015bn_phot'
    data_path = make_snana(
        source='SN2015bn',
        output_dir=output_dir,
        verbose=False,
    )

    data_path = output_dir / os.path.basename(data_path)
    text = data_path.read_text()
    observations = _snana_rows(data_path, 'OBS:')
    phot = get_lc('2015bn', data_dir=data_dir)
    expected = np.sum(
        (np.asarray(phot['UL'], dtype=str) == 'False') &
        (np.asarray(phot['Ignore'], dtype=str) == 'False') &
        np.isfinite(np.asarray(phot['Mag'], dtype=float)))
    assert '# PHOTOMETRY_TYPE = phot' in text
    assert len(observations) == expected
    assert np.isclose(float(observations[0][0]), 57042.03)


def test_make_snana_object_can_select_rest_model(tmp_path):
    data_path = make_snana(
        source='2015bn',
        lc_type='rest',
        output_dir=tmp_path,
        phase_range=(-1, 1),
        wavelength_range=(4000, 5000),
        verbose=False,
    )

    text = (tmp_path / os.path.basename(data_path)).read_text()
    assert '# PHOTOMETRY_TYPE = rest' in text
    assert 'REDSHIFT_FINAL: 0.00000000 +- 0.0' in text


def test_make_snana_both_keeps_all_spectra_in_one_file(tmp_path):
    data_path = make_snana(
        source='SN2015bn',
        data_type='both',
        output_dir=tmp_path,
        phase_range=(-30, 0),
        wavelength_range=(3000, 9000),
        wavelength_step=100,
        verbose=False,
    )

    data_path = tmp_path / os.path.basename(data_path)
    text = data_path.read_text()
    assert len(_snana_rows(data_path, 'OBS:')) > 0
    assert text.count('SPECTRUM_ID:') > 1
    assert text.count('SPECTRUM_ID:') == text.count('END_SPECTRUM:')
    assert 'NVAR_SPEC: 4' in text
    assert 'VARNAMES_SPEC: LAMMIN LAMMAX FLAM FLAMERR' in text
    assert not (tmp_path / 'SED.INFO').exists()


def test_make_snana_simsed_peak_photometry(tmp_path):
    output_dir = tmp_path / 'peak_simsed'
    data_path = make_snana(
        output_format='simsed',
        output_dir=output_dir,
        phase_range=(-2, 2),
        wavelength_range=(3000, 5000),
        wavelength_step=100,
        verbose=False,
    )

    data = np.loadtxt(data_path)
    phases = np.unique(data[:, 0])
    wavelengths = np.unique(data[:, 1])
    assert np.array_equal(phases, np.arange(-2, 3))
    assert np.allclose(np.diff(wavelengths), 100.0)
    assert data.shape == (len(phases) * len(wavelengths), 3)
    assert np.all(np.isfinite(data[:, 2]))
    assert np.all(data[:, 2] > 0)

    info = (output_dir / 'SED.INFO').read_text()
    assert 'FLUX_SCALE: 1.0' in info
    assert 'OPTMASK_T0SHIFT_PEAKMAG: 0' in info
    assert 'NPAR: 1' in info
    assert 'PARNAMES: SLSN_INDEX' in info
    assert 'SED: slsne_peak_phot.dat 1' in info


def test_make_snana_simsed_average_spectroscopy(tmp_path):
    output_dir = tmp_path / 'peak_spec'
    data_path = make_snana(
        source='peak',
        data_type='spectroscopy',
        output_format='simsed',
        output_dir=output_dir,
        wavelength_range=(3000, 4000),
        wavelength_step=20,
        verbose=False,
    )

    data = np.loadtxt(data_path)
    phases = np.unique(data[:, 0])
    wavelengths = np.unique(data[:, 1])
    assert len(phases) == 8
    assert phases[0] == -50.0
    assert phases[-1] == 130.0
    assert np.allclose(np.diff(wavelengths), 20.0)
    assert np.all(data[:, 2] >= 0)
    assert np.nanmax(data[:, 2]) < 10.0
    assert 'FLUX_UNITS: erg/s/cm^2/Angstrom at 10 pc' in (
        output_dir / 'SED.INFO').read_text()


def test_make_snana_does_not_overwrite_by_default(tmp_path):
    make_snana(
        output_dir=tmp_path,
        phase_range=(-1, 1),
        wavelength_range=(4000, 5000),
        wavelength_step=100,
        verbose=False,
    )
    with pytest.raises(FileExistsError):
        make_snana(
            output_dir=tmp_path,
            phase_range=(-1, 1),
            wavelength_range=(4000, 5000),
            wavelength_step=100,
            verbose=False,
        )
