"""
This file contains general utilities to process the data from the slsne package.

Written by Sebastian Gomez, 2024.
"""

# Import necessary packages
import os
import glob
import numpy as np
from astropy import table
import re
import json
from matplotlib.pyplot import cm
from astropy import units as u
from astropy.cosmology import Planck18 as cosmo

# Speed of light in Angstrom / s, used to convert F_nu <-> F_lambda
C_AA = 2.99792458e18
# Zeropoint of the AB magnitude system in erg / s / cm^2 / Hz (m_AB = -2.5 log10(F_nu) - 48.6)
AB_ZEROPOINT = 48.6

# Get directory with reference data
current_file_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(current_file_dir, 'ref_data')

# Color-blind friendly red and green colors
cb_g = [0.288921, 0.758394, 0.428426, 1.]
cb_r = [0.862745, 0.078431, 0.235294, 1.]

# Map of references
cite_map = {'CPCS': '2019CoSka..49..125Z',
            'Gaia': '2016pas..conf...65W',
            'MDS': '2020ApJ...905...94V',
            'ThisWork': '2024arXiv240707946G',
            'ZTF': '2019PASP..131a8002B'}


def get_data_table(data_dir=data_dir):
    """
    Read in the data table with the names of the supernovae,
    their redshifts, and other key parameters.

    Parameters
    ----------
    data_dir : str
        Name of directory that contains the data table.

    Returns
    -------
    data_table : astropy.table.table.Table
        Astropy table with the the SLSNe and all their parameters.
    """
    data_table = table.Table.read(os.path.join(data_dir, 'sne_data.txt'), format='ascii')
    return data_table


def get_use_names(data_dir=data_dir):
    """
    Read in the list of SLSNe that are to be used in the
    reference database.

    Parameters
    ----------
    data_dir : str
        Name of directory that contains the 'use_names.txt' file.

    Returns
    -------
    use_names : np.array
        Array with the names of the SLSNe to be used.
    """
    use_names = np.genfromtxt(os.path.join(data_dir, 'use_names.txt'), dtype='str')
    return use_names


def define_filters(data_dir=data_dir):
    """
    Create an Astropy table with a list of filters, their central
    wavelengths in angstroms, and their zeropoint in Jy, accounting
    for the different values for different telescopes in the database.
    Telescopes with known central wavelengths and zeropoints will be read
    out of 'filter_reference.txt', and anything that is not there will
    be assigned a generic filter from 'generic_reference.txt'

    Parameters
    ----------
    data_dir : str
        Name of directory that contains the 'filter_reference.txt' and
        'generic_reference.txt' files.

    Returns
    -------
    filters : astropy.table.table.Table
        Astropy table with filters, their telescope, instrument, system (AB or Vega),
        their central wavelength, and zeropoint
    """

    # Import filter parameters
    generics = table.Table.read(os.path.join(data_dir, 'generic_reference.txt'), format='ascii')
    filters_in = table.Table.read(os.path.join(data_dir, 'filter_reference.txt'), format='ascii')

    # Assign generic values to filters
    filters_in['Cenwave'][filters_in['Cenwave'] == 'Generic'] = \
                         [generics['Cenwave'][(generics['Filter'] == i['Filter']) &
                          (generics['System'] == i['System'])][0]
                          for i in filters_in[filters_in['Cenwave'] == 'Generic']]
    filters_in['Zeropoint'][filters_in['Zeropoint'] == 'Generic'] = \
                           [generics['Zeropoint'][(generics['Filter'] == i['Filter']) &
                            (generics['System'] == i['System'])][0]
                            for i in filters_in[filters_in['Zeropoint'] == 'Generic']]

    # Create a generic column
    generic_col = table.Column(['Generic'] * len(generics))
    generics.add_columns((generic_col, generic_col), names=('Telescope', 'Instrument'))

    # Reorder columns
    columns = filters_in.colnames
    generics = generics[columns]

    # Make sure all types are floats
    filters_in['Cenwave'] = filters_in['Cenwave'].astype(float)
    filters_in['Zeropoint'] = filters_in['Zeropoint'].astype(float)

    # Append generics to filters
    filters = table.vstack([filters_in, generics])

    return filters


# Import filter parameters
filters = define_filters()


def get_cenwave(filter_name, telescope=None, instrument=None, system=None, filters=filters,
                verbose=True, return_zp=False):
    """
    Get the central wavelength in angstroms for a filter from
    an optional telescope and instrument. Optionally also
    return the zeropoint of that filter in Janskys.

    Parameters
    ----------
    filter_name : str
        Name of filter
    telescope : str, default None
        Optional name of telescope
    instrument : str, default None
        Optional name of instrument
    system : str, default 'AB'
        System of filter, either AB or Vega
        Required if return_zp=True
    filters : astropy.Table
        Table containing filter information
        generated with define_filters()
    verbose : bool, default True
        Option to print statements about
        filter choices.
    return_zp : bool, default False
        Optionally return the zeropoint

    Returns
    -------
    cenwave : float
        Value of central wavelength of filter in angstroms
    zeropoint : float
        Value of zeropoint of filter in Jy
    """

    if verbose:
        print('\n')
    if return_zp:
        if system not in ['Vega', 'AB']:
            raise KeyError(f'system "{system}" not known, it must be "AB" or "Vega".')
        elif system == 'AB':
            zeropoint = 3631.0
        elif system == 'Vega':
            pass
    else:
        # Set default system to AB if no zeropoint is requested, since the system
        # does not matter for the central wavelength.
        system = 'AB'
        zeropoint = 3631.0

    # Is filter a Swift filter?
    is_swift = any(i in filter_name.lower() for i in ['swift', 'uvot'])

    if is_swift:
        if verbose:
            print(f'Assuming "{filter_name}" is a Swift/UVOT filter.')
        # Use appropriate table and rename filter name
        filter_name = re.sub(r"swift|uvot|_|-|\.", "", filter_name, flags=re.IGNORECASE)
        use_filters = filters[(filters['Telescope'] == 'Swift') & (filters['System'] == system) &
                              (filters['Filter'] == filter_name)]
        instrument = 'UVOT'
        telescope = 'Swift'
        if len(use_filters) == 0:
            raise KeyError(f'filter_name "{filter_name}" with system "{system}" is not a known Swift filter.')
    else:
        if (telescope is not None) & (instrument is not None):
            use_filters = filters[(filters['Filter'] == filter_name) & (filters['System'] == system) &
                                  (filters['Telescope'] == telescope) & (filters['Instrument'] == instrument)]
            if len(use_filters) == 0:
                raise KeyError(f'filter_name "{filter_name}" with system "{system}",'
                               f' telescope "{telescope}", and instrument "{instrument}" is not known.')
        elif (telescope is not None):
            use_filters = filters[(filters['Filter'] == filter_name) & (filters['System'] == system) &
                                  (filters['Telescope'] == telescope)]
            new_telescopes = ', '.join(list(np.unique(filters[(filters['Filter'] == filter_name) &
                                                      (filters['System'] == system)]['Telescope'])))
            if len(use_filters) == 0:
                raise KeyError(f'filter_name "{filter_name}" with system "{system}"'
                               f' telescope "{telescope}" is not known, try from {new_telescopes}')
        elif (instrument is not None):
            use_filters = filters[(filters['Filter'] == filter_name) & (filters['System'] == system) &
                                  (filters['Instrument'] == instrument)]
            new_instruments = ', '.join(list(np.unique(filters[(filters['Filter'] == filter_name) &
                                                       (filters['System'] == system)]['Instrument'])))
            if len(use_filters) == 0:
                raise KeyError(f'filter_name "{filter_name}" with system "{system}"'
                               f' instrument "{instrument}" is not known, try from {new_instruments}')
        else:
            use_filters = filters[(filters['Filter'] == filter_name) & (filters['System'] == system)]
            if len(use_filters) == 0:
                raise KeyError(f'filter_name "{filter_name}" with system "{system}" is not known.')

    # If only one filter found, use that one
    if len(use_filters) == 1:
        cenwave = use_filters['Cenwave'][0]
        new_telescope = use_filters['Telescope'][0]
        new_instrument = use_filters['Instrument'][0]
        if return_zp:
            zeropoint = use_filters['Zeropoint'][0]
            zp_message = f'and zeropoint of {zeropoint} '
        else:
            zp_message = ''
        if verbose:
            print(f'Central wavelength of {cenwave} {zp_message}found for filter "{filter_name}"'
                  f' with system "{system}", telescope "{new_telescope}", and instrument "{new_instrument}".')
    else:
        new_telescopes = list(table.unique(use_filters['Telescope', 'Instrument'])['Telescope'])
        new_instruments = list(table.unique(use_filters['Telescope', 'Instrument'])['Instrument'])
        if verbose:
            print(f'Warning: Multiple instances found for filter "{filter_name}" with system '
                  f'"{system}" from telescopes {new_telescopes} and instruments {new_instruments}.')
        # If multiple filters found, default to generic.
        if 'Generic' in use_filters['Telescope']:
            cenwave = use_filters['Cenwave'][use_filters['Telescope'] == 'Generic'][0]
            if return_zp:
                zeropoint = use_filters['Zeropoint'][use_filters['Telescope'] == 'Generic'][0]
                zp_message = f'and zeropoint of {zeropoint} '
            else:
                zp_message = ''
            if verbose:
                print(f'Central wavelength of {cenwave} {zp_message}selected for "{filter_name}" with system'
                      f' "{system}" and "Generic" instrument and telescope.')
        else:
            cenwave = use_filters['Cenwave'][0]
            new_telescope = use_filters['Telescope'][0]
            new_instrument = use_filters['Instrument'][0]
            new_system = use_filters['System'][0]
            if return_zp:
                zeropoint = use_filters['Zeropoint'][0]
                zp_message = f'and zeropoint of {zeropoint} '
            else:
                zp_message = ''
            if verbose:
                print(f'No "Generic" entry found for filter "{filter_name}" with system "{system}",'
                      f' instrument "{instrument}", and telescope "{telescope}"; defaulting to a central'
                      f' wavelength of {cenwave} {zp_message}with system "{new_system}" from telescope'
                      f' "{new_telescope}" and instrument "{new_instrument}"')

    if return_zp:
        return cenwave, zeropoint
    else:
        return cenwave


def quick_cenwave_zeropoint(phot, filters=filters):
    """
    Obtain the central wavelength in angstroms and zeropoints in Jansky
    for a set of photometry phot that has already been verified and
    properly processed, with only known filters. Unlike get_cenwave(),
    this function will only run minimal checks. If this fails, use
    check_filters() to diagnose.

    Parameters
    ----------
    phot : astropy.Table
        Table with phot
    filters : astropy.Table
        Table containing filter information
        generated with define_filters()

    Returns
    -------
    cenwaves : np.array
        Array of central wavelengths in angstroms
    zeropoints : np.array
        Array of zeropoints in Jy
    """

    # Verify that the columns exist
    for column in ['Telescope', 'Instrument', 'System', 'Filter']:
        if column not in phot.colnames:
            raise KeyError(f'Column {column} is a required column in phot Table')

    # Obtain the corresponding central wavelengths and zeropoints of all items in phot
    cenwaves, zeropoints = np.array([list(filters['Cenwave', 'Zeropoint'][((filters['Telescope'] == k['Telescope']) &
                                                                           (filters['Instrument'] == k['Instrument']) &
                                                                           (filters['System'] == k['System']) &
                                                                           (filters['Filter'] == k['Filter']))][0])
                                    for k in phot]).astype(float).T

    return cenwaves, zeropoints


def check_filters(phot, filters=filters):
    """
    If quick_cenwave_zeropoint() failed, that is likely because
    one of the filters in the phot table is not found in filters.
    This function will find the broken filters and point them out.

    Parameters
    ----------
    phot : astropy.Table
        Table with phot
    filters : astropy.Table
        Table containing filter information
        generated with define_filters()

    Returns
    -------
    Nothing, it just tells you what you did wrong.
    """

    # Verify that the columns exist
    for column in ['Telescope', 'Instrument', 'System', 'Filter']:
        if column not in phot.colnames:
            raise KeyError(f'Column {column} is a required column in phot Table')

    for k in phot:
        telescope, instrument, system, band = k['Telescope'], k['Instrument'], k['System'], k['Filter']
        use_filters = (filters['Telescope'] == telescope) & (filters['Instrument'] == instrument) & \
                      (filters['System'] == system) & (filters['Filter'] == band)
        if sum(use_filters) == 0:
            print(f'Combination of telescope "{telescope}", instrument "{instrument}",'
                  f' system "{system}", and filter "{band}" not found in filter database.')
        elif sum(use_filters) > 1:
            print(f'Combination of telescope "{telescope}", instrument "{instrument}",'
                  f' system "{system}", and filter "{band}" has more than one entry, {len(use_filters)}.')
        else:
            pass


def plot_colors(band):
    """
    Assign a matplotlib color to a given band, if the filter
    is not known, the color will be black.

    Parameters
    ----------
    band : str
        Name of filter.

    Returns
    -------
    color : str
        Matplotlib color for the given band.
    """

    # Assign matplotlib colors to Swift bands
    colors_UVOT = cm.rainbow(np.linspace(0, 1, 7))

    # Create a dictionary mapping bands to colors
    band_color_map = {
        "u": 'navy', "u'": 'navy', "U": 'navy',
        "g": 'g', "g'": 'g',
        'r': 'r', "r'": 'r', 'R': 'r', 'Rs': 'r',
        'i': 'maroon', "i'": 'maroon', 'I': 'maroon',
        "z": 'saddlebrown', "z'": 'saddlebrown',
        'V': 'lawngreen',
        'B': 'darkcyan',
        'C': 'c',
        'w': 'goldenrod',
        'G': 'orange',
        'W1': 'deeppink',
        'W2': 'tomato',
        'orange': 'gold',
        'cyan': 'blue',
        'Clear': 'magenta',
        'UVM2': colors_UVOT[0],
        'UVW1': colors_UVOT[1],
        'UVW2': colors_UVOT[2],
        'F475W': 'lightsteelblue',
        'F625W': 'slategray',
        'F775W': 'tan',
        'F850LP': 'gray',
        'H': 'hotpink',
        'J': 'mediumvioletred',
        'K': 'palevioletred', "Ks": 'palevioletred',
        'Y': 'indigo', "y": 'indigo',
        'v': 'aquamarine',
        'F062': '#003366',
        'F087': '#0077BB',
        'F106': '#99DDFF',
        'F129': '#44BB99',
        'F158': '#EEDD88',
        'F184': '#EE8866',
        'F213': '#B704C2',
        'F146': '#994455'
    }

    # Get the color for the given band, default to 'k' if not found
    return band_color_map.get(band, 'k')


def get_lc(object_name, lc_type='phot', data_dir=data_dir):
    """
    Get the light curve of a supernova from the reference data directory.

    Parameters
    ----------
    object_name : str
        Name of the supernova to get the light curve from.
    lc_type : str, default 'phot'
        Type of light curve to get. Can be 'phot', 'model',
        'bol' or 'rest'.
        'phot' - Observed photometry of the SN.
        'model' - MOSFiT light curve model of the photometry.
        'bol' - Bolometric parameters of the SN.
        'rest' - Rest-frame MOSFiT light curve model.
    data_dir : str
        Reference-data directory. Defaults to the packaged data.
    Returns
    -------
    lc : astropy.table.table.Table
        Light curve of the supernova.
    """

    # Import light curve data
    if lc_type == 'phot':
        lc = table.Table.read(os.path.join(data_dir, 'supernovae',
                                           object_name, f'{object_name}.txt'), format='ascii')
    elif lc_type == 'model':
        lc = table.Table.read(os.path.join(data_dir, 'supernovae',
                                           object_name, f'{object_name}_model.txt'), format='ascii')
    elif lc_type == 'rest':
        lc = table.Table.read(os.path.join(data_dir, 'supernovae',
                                           object_name, f'{object_name}_rest.txt'), format='ascii')
    elif lc_type == 'bol':
        lc = table.Table.read(os.path.join(data_dir, 'supernovae',
                                           object_name, f'{object_name}_bol.txt'), format='ascii')
    else:
        raise ValueError(f'lc_type {lc_type} must be phot, model, bol, or rest.')

    return lc


def calc_DL(redshift):
    """
    Calculate the luminosity distance in pc for a given redshift.

    Parameters
    ----------
    redshift : float
        Redshift of the object

    Returns
    -------
    DL : float
        Luminosity distance in pc
    """
    DL = cosmo.luminosity_distance(redshift).to(u.pc).value
    return DL


def calc_DM(redshift):
    """
    Calculate the distance modulus for a given redshift.

    Parameters
    ----------
    redshift : float
        Redshift of the object

    Returns
    -------
    DM : float
        Distance modulus
    """
    DL = calc_DL(redshift)
    DM = 5 * np.log10(DL / 10)
    return DM


def calc_flux_lum(phot, redshift, return_lambda=False):
    """
    Calculate F_lambda and L_lambda for a photometry file,
    given a redshift.

    Parameters
    ----------
    phot : astropy.table.Table
        Table with photometry data
    redshift : float
        Redshift of the object
    return_lambda : bool, default False
        If True, return the wavelength of the filter
        in angstroms.

    Returns
    -------
    F_lambda : array
        Array of flux values in erg/s/cm^2/A
    L_lambda : array
        Array of luminosity values in erg/s/A
    lambda_AA : array, optional
        Array of central wavelengths in angstroms.
    """

    # If 'zeropoint' or 'cenwave' not in phot, calculate them using quick_cenwave_zeropoint
    if not all([i in phot.keys() for i in ['zeropoint', 'cenwave']]):
        cenwaves, zeropoints = quick_cenwave_zeropoint(phot)
        phot['zeropoint'] = zeropoints
        phot['cenwave'] = cenwaves

    # Make sure Mag is a key in phot
    if not all([i in phot.keys() for i in ['Mag']]):
        raise ValueError('Photometry table must have keys "Mag"')

    # Calculate the luminosity distance
    DL = calc_DL(redshift) * u.pc

    # Convert to F_nu using zeropoints in table
    F_nu_phot = 10 ** (-0.4 * phot['Mag']) * (phot['zeropoint'] * u.Jy)

    # Calculate flux
    F_lambda = F_nu_phot.to(u.erg / u.s / u.cm / u.cm / u.AA, equivalencies=u.spectral_density(phot['cenwave'] * u.AA))

    # Calculate luminosity
    L_lambda = F_lambda * 4 * np.pi * DL.to(u.cm) ** 2 * (1 + redshift)

    if return_lambda:
        lambda_AA = np.array(phot['cenwave']) * u.AA
        return F_lambda, L_lambda, lambda_AA
    else:
        return F_lambda, L_lambda


def create_json(object_name, output_dir, default_err=0.1, phot=None,
                reference='DR1'):
    """
    Create the JSON file that MOSFiT needs to fit the photometry
    from a photometry file of a known SLSN in the reference database.

    Parameters
    ----------
    object_name : str
        Name of the SLSN.
    output_dir : str
        Name of the directory where the JSON file will be
    default_err : float, default 0.1
        Default error to use for the photometry when it
        is missing or equal to 0.
    phot : astropy.table.Table, default None
        Table with the photometry data. If None, the
        photometry will be read from the reference database.
    reference : str, default 'DR1'
        Reference to use for the photometry, default of
        'DR1' will use 'Gomez et al. 2024'.

    Returns
    -------
    Nothing, it just saves the JSON file.
    """

    # Get photometry table
    if phot is None:
        phot = get_lc(object_name)

    # Rename columns into MOSFiT format
    use = phot['Ignore'] == 'False'
    time = phot[use]['MJD'].astype(float)
    magnitude = phot[use]['Mag'].astype(float)
    e_magnitude = phot[use]['MagErr'].astype(float)
    upperlimit = np.array([False] * len(time))
    upperlimit[phot[use]['UL'] == 'True'] = True
    band = np.array(phot[use]['Filter']).astype(str)
    telescope = np.array(phot[use]['Telescope']).astype(str)
    instrument = np.array(phot[use]['Instrument']).astype(str)
    system = np.array(phot[use]['System']).astype(str)
    u_time = ['MJD'] * len(time)
    source = ['1'] * len(time)

    # Replace value of e_magnitude when there is none
    e_magnitude[e_magnitude == 0.0] = default_err
    e_magnitude[np.isnan(e_magnitude)] = default_err

    # Create output table
    output = table.Table([time, magnitude, e_magnitude, upperlimit, band, telescope, instrument, system,
                          u_time, source],
                         names=['time', 'magnitude', 'e_magnitude', 'upperlimit', 'band', 'telescope',
                                'instrument', 'system', 'u_time', 'source'])

    # Convert to Pandas
    photometry = output.to_pandas().to_dict(orient='records')

    # Format citation
    if reference == 'DR1':
        reference = 'Gomez et al. 2024'

    # Create data dictionary for MOSFiT data
    template = {
        object_name: {
            "name": object_name,
            "sources": [
                {
                    "name": reference,
                    "alias": "1"
                }
            ],
            "alias": [
                {
                    "value": object_name,
                    "source": "1"
                }
            ],
            "photometry": []
        }
    }
    template[object_name]['photometry'] = photometry

    # Save output
    print(f'\nSaving JSON file for {object_name}...')
    file_path = os.path.join(output_dir, f'{object_name}.json')
    with open(file_path, 'w') as file:
        json.dump(template, file, indent=4)


def calc_percentile(samples):
    """
    This function calculates the 1-sigma uncertainties
    for the samples.

    Parameters
    ----------
    samples : np.ndarray
        The samples to calculate the uncertainties.

    Returns
    -------
    output : tuple
        The median, upper uncertainty, and lower uncertainty
        of the samples.
    """
    values = np.percentile(samples, [15.87, 50, 84.13])
    output = values[1], values[2] - values[1], values[1] - values[0]
    return output


def get_params(object_name=None, param_names=None, local_dir=None):
    """
    Get the parameters of a supernova from the reference database.

    Parameters
    ----------
    object_name : str, default None
        Name of the supernova to get the light curve from.
        If None, all parameters will be returned
    param_names : list, optional
        List of parameter names to get from the reference table.
    local_dir : bool, default False
        If True, the parameters will be read from the local
        directory.

    Returns
    -------
    params : astropy.table.Table
        Table with the parameters of the supernova.
    """

    # Make sure param_names is a list
    if type(param_names) is str:
        param_names = [param_names]

    # Import light curve data
    if object_name is None:
        params = table.Table.read(os.path.join(data_dir, 'all_parameters.txt'), format='ascii')

        # Get requested parameters
        if param_names is not None:
            format_names = [f"{param}_{suffix}" for param in param_names for suffix in ['med', 'up', 'lo']]
            params = params[format_names]

        return params
    else:
        if local_dir is None:
            params = table.Table.read(os.path.join(data_dir, 'supernovae',
                                                   object_name, f'{object_name}_params.txt'), format='ascii')
            # Read reference data from sne_data file
            data_table = get_data_table()
            ref_data = data_table[data_table['Name'] == object_name]

            # Append ref_data to the params table metadata
            # For all keys in ref_data
            for key in ref_data.keys():
                params.meta[key] = ref_data[key][0]

        else:
            params = table.Table.read(os.path.join(local_dir,
                                                   object_name, 'jupyter', 'output_parameters.txt'), format='ascii')
        return params


def create_parameters(output_dir=None, use_names=None, local_dir=None):
    """
    This function creates a table with the parameters of all
    the SLSNe in the reference database.

    Parameters
    ----------
    output_dir : str, default None
        Name of the directory where the output table will
        be saved. If None, the table will not be saved.
    use_names : np.array, default None
        List with the names of the SLSNe to be used.
        If None, all SLSNe will be used.
    local_dir : str, default None
        Name of the directory where the parameters are stored.
        If None, the parameters will be read from the reference
        database.

    Returns
    -------
    output : astropy.table.Table
        Table with the parameters of all the SLSNe.
    """

    # Get data table and supernovae names
    data_table = get_data_table()
    if use_names is None:
        use_names = get_use_names()

    # Get parameter names from a default object
    params = get_params(use_names[0], local_dir=local_dir)
    colnames = np.array(params.colnames)
    colnames[colnames == 'kenergy'] = 'log(kenergy)'
    colnames[colnames == 'TSD'] = 'log(TSD)'
    use_columns = ['redshift'] + list(colnames) + ['1frac', 'efficiency']
    colnames = ['name'] + [item for sublist in [[f'{i}_lo', f'{i}_med', f'{i}_up']
                                                for i in use_columns] for item in sublist]

    # Create output table
    data = np.zeros((len(use_names), len(colnames)))
    output = table.Table(data=data, names=colnames)

    # Make the first column the names for use_names
    output['name'] = use_names

    for i in range(len(use_names)):
        object_name = use_names[i]
        print(i + 1, '/', len(use_names), object_name)

        # Read parameter file
        params = get_params(object_name, local_dir=local_dir)

        # Find the corresponding object in data_table
        match = data_table['Name'] == object_name
        redshift = data_table['Redshift'][match][0]
        output[i]['redshift_med'] = redshift

        for column in params.colnames:
            # Calculate mean and 1-sigma errors
            if column == 'kenergy':
                med, up, lo = calc_percentile(np.log10(1.0e51 * params[column]))
                output[i]['log(kenergy)_lo'] = lo
                output[i]['log(kenergy)_med'] = med
                output[i]['log(kenergy)_up'] = up
            elif column == 'TSD':
                med, up, lo = calc_percentile(np.log10(params[column]))
                output[i]['log(TSD)_lo'] = lo
                output[i]['log(TSD)_med'] = med
                output[i]['log(TSD)_up'] = up
            else:
                med, up, lo = calc_percentile(params[column])
                output[i][f'{column}_lo'] = lo
                output[i][f'{column}_med'] = med
                output[i][f'{column}_up'] = up

        # Calculate 1 - frac
        frac1 = 1 - params['frac']
        med, up, lo = calc_percentile(frac1)
        output[i]['1frac_lo'] = lo
        output[i]['1frac_med'] = med
        output[i]['1frac_up'] = up

        # Calculate efficiency
        E_rad = 10 ** params['log(E_rad)']
        E_kin = 1.0e51 * params['kenergy']
        efficiency = E_rad / E_kin
        med, up, lo = calc_percentile(efficiency)
        output[i]['efficiency_lo'] = lo
        output[i]['efficiency_med'] = med
        output[i]['efficiency_up'] = up

    # Return output
    if output_dir is not None:
        # Round off all columns to 5 decimal places, except the first column
        for column in output.colnames[1:]:
            output[column] = np.round(output[column], 5)
        output.write(os.path.join(output_dir, 'all_parameters.txt'), format='ascii.fixed_width',
                     delimiter=None, overwrite=True)
    else:
        return output


def get_references(object_names=None):
    """
    Print out the ADS bibcodes for the references used for either all
    the SLSNe in the reference database or a specific list of SLSNe.

    Parameters
    ----------
    object_names : np.array, default None
        List with the names of the SLSNe to get the references from.
        If None, all SLSNe will be used.

    Returns
    -------
    Nothing, it just prints out the references.
    """

    # Open Bibtex file
    bibtex_file_path = os.path.join(data_dir, 'references.bib')
    with open(bibtex_file_path, 'r') as file:
        bibtex_content = file.read()

    if object_names is None:
        object_names = get_use_names()

    # Make sure object_names is a list
    if type(object_names) is str:
        object_names = [object_names]

    # Get all the bibcodes for all objects in object_names
    bibcodes = np.array([])
    for object_name in object_names:
        source = get_lc(object_name)['Source']
        bibcodes = np.append(bibcodes, source)

    # Replace values in cite_map with their bibcodes
    for key in cite_map.keys():
        bibcodes[bibcodes == key] = cite_map[key]

    # Append Gomez et al. 2024 paper
    bibcodes = np.append(bibcodes, '2024arXiv240707946G')

    # Unique bibcodes
    bibcodes = np.unique(bibcodes)
    used_codes = []

    # Print out the references
    for bibcode in bibcodes:
        # Regex to find the entry with the given bibcode
        pattern = re.compile(
            r'@(ARTICLE|INPROCEEDINGS|PHDTHESIS){' + re.escape(bibcode) + r',.*?^}',
            re.DOTALL | re.MULTILINE
        )
        match = pattern.search(bibtex_content)

        if match:
            print(match.group(0), '\n')
            used_codes.append(bibcode)

    # Print out the bibcodes that were used
    print('Bibcodes used in this work:')
    print("\\citep{%s}" % (', '.join(np.sort(used_codes))))


def absmag_to_flambda(absmag, wave_AA, mag_system='AB'):
    """
    Convert absolute AB magnitude to rest-frame ``F_lambda`` at 10 pc.

    Parameters
    ----------
    absmag : float or np.ndarray
        Absolute magnitude(s).
    wave_AA : float or np.ndarray
        Wavelength(s) corresponding to ``absmag``, in Angstrom.
    mag_system : str, default 'AB'
        Magnitude system of the input. The SLSNe model products use AB
        magnitudes, so no other system is supported.

    Returns
    -------
    f_lambda : float or np.ndarray
        Flux density in erg / s / cm^2 / Angstrom at 10 pc.
    """
    if str(mag_system).upper() != 'AB':
        raise ValueError(f'mag_system "{mag_system}" is not supported; use "AB".')

    wave_AA = np.asarray(wave_AA, dtype=float)
    if np.any(wave_AA <= 0):
        raise ValueError('All wavelengths must be positive.')

    f_nu = 10 ** (-0.4 * (np.asarray(absmag, dtype=float) + AB_ZEROPOINT))
    return f_nu * C_AA / wave_AA ** 2


def _normalize_object_name(source):
    """Match names such as ``SN2015bn`` to the packaged ``2015bn`` folder."""
    return re.sub(
        r'^(SN|AT)\s*(?=\d{4})', '', str(source), flags=re.IGNORECASE).strip()


def _validate_range(value, name):
    """Validate an optional increasing two-element numeric range."""
    if value is None:
        return None
    if len(value) != 2:
        raise ValueError(f'{name} must contain exactly two values.')
    value = tuple(float(item) for item in value)
    if not np.all(np.isfinite(value)) or value[0] >= value[1]:
        raise ValueError(f'{name} must be finite and strictly increasing.')
    return value


def _uniform_wave_grid(input_wave, wavelength_step, wavelength_range=None):
    """Make the uniform wavelength grid required by a SNANA SIMSED model."""
    input_wave = np.asarray(input_wave, dtype=float)
    finite = np.isfinite(input_wave)
    if finite.sum() < 2:
        raise ValueError('At least two finite wavelengths are required.')

    wavelength_range = _validate_range(wavelength_range, 'wavelength_range')
    wave_min = np.nanmin(input_wave)
    wave_max = np.nanmax(input_wave)
    if wavelength_range is not None:
        wave_min = max(wave_min, wavelength_range[0])
        wave_max = min(wave_max, wavelength_range[1])

    wave_start = np.ceil(wave_min / wavelength_step) * wavelength_step
    wave_stop = np.floor(wave_max / wavelength_step) * wavelength_step
    if wave_start >= wave_stop:
        raise ValueError('The wavelength range contains fewer than two output bins.')
    return np.arange(wave_start, wave_stop + 0.5 * wavelength_step,
                     wavelength_step, dtype=float)


def _extract_mesh_axes(mesh, magnitude_key):
    """Extract one-dimensional axes and a phase-by-wavelength magnitude grid."""
    required = {'phase', 'wavelength', magnitude_key}
    missing = required.difference(mesh.files)
    if missing:
        raise KeyError(f'Mesh is missing required array(s): {", ".join(sorted(missing))}.')

    phase_grid = np.asarray(mesh['phase'], dtype=float)
    wave_grid = np.asarray(mesh['wavelength'], dtype=float)
    magnitude = np.asarray(mesh[magnitude_key], dtype=float)

    if phase_grid.ndim == 1 and wave_grid.ndim == 1:
        phase = phase_grid
        wave = wave_grid
    elif phase_grid.shape == magnitude.shape and wave_grid.shape == magnitude.shape:
        if (np.allclose(phase_grid, phase_grid[:, :1]) and
                np.allclose(wave_grid, wave_grid[:1, :])):
            phase = phase_grid[:, 0]
            wave = wave_grid[0, :]
        elif (np.allclose(phase_grid, phase_grid[:1, :]) and
              np.allclose(wave_grid, wave_grid[:, :1])):
            phase = phase_grid[0, :]
            wave = wave_grid[:, 0]
            magnitude = magnitude.T
        else:
            raise ValueError('Could not identify the phase and wavelength axes in the mesh.')
    else:
        raise ValueError('Mesh phase, wavelength, and magnitude arrays have incompatible shapes.')

    if magnitude.shape != (len(phase), len(wave)):
        raise ValueError('Magnitude mesh must have shape (number of phases, number of wavelengths).')
    return phase, wave, magnitude


def _object_context(source, phase_reference, data_dir):
    """Return the catalog metadata needed for an individual object."""
    object_name = _normalize_object_name(source)
    data_table = get_data_table(data_dir=data_dir)
    object_row = data_table[data_table['Name'] == object_name]
    if len(object_row) == 0:
        raise ValueError(f'Object "{object_name}" is not in sne_data.txt.')

    redshift = float(object_row['Redshift'][0])
    reference_column = 'Peak' if phase_reference == 'peak' else 'Explosion'
    reference_mjd = float(object_row[reference_column][0])
    return object_name, object_row[0], redshift, reference_mjd


def _native_magnitude_to_ab(magnitude, zeropoint):
    """Convert magnitudes with a zeropoint in Jy to AB magnitudes."""
    f_nu_jy = np.asarray(zeropoint, dtype=float) * 10 ** (
        -0.4 * np.asarray(magnitude, dtype=float))
    return -2.5 * np.log10(f_nu_jy / 3631.0)


def _object_photometry_samples(source, phase_reference, magnitude_key,
                               photometry_type, data_dir):
    """Read observed, observer-frame model, or rest-frame object photometry."""
    photometry_type = str(photometry_type).lower()
    if photometry_type not in ('phot', 'model', 'rest'):
        raise ValueError('photometry_type must be "phot", "model", or "rest".')

    object_name, object_row, redshift, reference_mjd = _object_context(
        source, phase_reference, data_dir)
    photometry = get_lc(
        object_name, lc_type=photometry_type, data_dir=data_dir)
    distance_modulus = calc_DM(redshift)

    if photometry_type == 'phot':
        if magnitude_key != 'magnitude':
            raise ValueError('magnitude_key must be "magnitude" for observed '
                             'photometry.')
        upper_limit = np.char.lower(
            np.asarray(photometry['UL'], dtype=str)) == 'true'
        ignored = np.char.lower(
            np.asarray(photometry['Ignore'], dtype=str)) == 'true'
        native_magnitude = np.asarray(photometry['Mag'], dtype=float)
        magnitude_error = np.asarray(photometry['MagErr'], dtype=float)
        observed_wave, zeropoint = quick_cenwave_zeropoint(
            photometry, filters=define_filters(data_dir))
        labels = np.array([
            f'{row["Telescope"]}/{row["Instrument"]}/'
            f'{row["Filter"]}/{row["System"]}'
            for row in photometry
        ])
        valid = (~upper_limit & ~ignored &
                 np.isfinite(native_magnitude) &
                 np.isfinite(np.asarray(photometry['MJD'], dtype=float)))
    else:
        magnitude_column = {
            'magnitude': 'Mean',
            'upper': 'Upper',
            'lower': 'Lower',
        }.get(magnitude_key)
        if magnitude_column is None:
            raise ValueError('magnitude_key must be "magnitude", "upper", '
                             'or "lower".')
        native_magnitude = np.asarray(
            photometry[magnitude_column], dtype=float)
        observed_wave = np.asarray(photometry['Cenwave'], dtype=float)
        upper = np.asarray(photometry['Upper'], dtype=float)
        center = np.asarray(photometry['Mean'], dtype=float)
        lower = np.asarray(photometry['Lower'], dtype=float)
        upper_valid = np.isfinite(upper) & (upper < 90.0)
        lower_valid = np.isfinite(lower) & (lower < 90.0)
        magnitude_error = np.full(len(photometry), np.nan)
        both = upper_valid & lower_valid
        magnitude_error[both] = 0.5 * np.abs(upper[both] - lower[both])
        only_upper = upper_valid & ~lower_valid & np.isfinite(center)
        magnitude_error[only_upper] = np.abs(
            upper[only_upper] - center[only_upper])
        only_lower = lower_valid & ~upper_valid & np.isfinite(center)
        magnitude_error[only_lower] = np.abs(
            lower[only_lower] - center[only_lower])
        labels = np.array([
            f'{filter_i}/{wave_i:.2f}A'
            for filter_i, wave_i in zip(
                photometry['Filter'], observed_wave)
        ])
        valid = (np.isfinite(native_magnitude) & (native_magnitude < 90.0) &
                 np.isfinite(np.asarray(photometry['MJD'], dtype=float)) &
                 np.isfinite(observed_wave))

        if photometry_type == 'model':
            zeropoint = np.asarray(photometry['Zeropoint'], dtype=float)
        else:
            # Rest-frame models are stored as absolute AB magnitudes.
            zeropoint = np.full(len(photometry), 3631.0)

    mjd = np.asarray(photometry['MJD'], dtype=float)[valid]
    native_magnitude = native_magnitude[valid]
    magnitude_error = magnitude_error[valid]
    observed_wave = np.asarray(observed_wave, dtype=float)[valid]
    labels = labels[valid]
    zeropoint = np.asarray(zeropoint, dtype=float)[valid]
    phases = (mjd - reference_mjd) / (1.0 + redshift)

    if photometry_type == 'rest':
        rest_wave = observed_wave
        absolute_ab = native_magnitude
        event_ab = native_magnitude
    else:
        event_ab = _native_magnitude_to_ab(native_magnitude, zeropoint)
        absolute_ab = (event_ab - distance_modulus +
                       2.5 * np.log10(1.0 + redshift))
        rest_wave = observed_wave / (1.0 + redshift)

    default_error = 0.1
    magnitude_error = np.where(
        np.isfinite(magnitude_error) & (magnitude_error > 0),
        magnitude_error, default_error)

    return {
        'object_name': object_name,
        'object_row': object_row,
        'redshift': redshift,
        'reference_mjd': reference_mjd,
        'mjd': mjd,
        'phase': phases,
        'observed_wave': observed_wave,
        'rest_wave': rest_wave,
        'absolute_ab': absolute_ab,
        'event_ab': event_ab,
        'magnitude_error': magnitude_error,
        'labels': labels,
        'photometry_type': photometry_type,
    }


def _object_photometry_grid(source, phase_reference, magnitude_key,
                            photometry_type, data_dir):
    """Interpolate an object's selected photometry into an absolute-AB grid."""
    samples = _object_photometry_samples(
        source, phase_reference, magnitude_key, photometry_type, data_dir)
    phases = np.round(np.asarray(samples['phase'], dtype=float), 6)
    waves = np.asarray(samples['rest_wave'], dtype=float)
    magnitudes = np.asarray(samples['absolute_ab'], dtype=float)

    unique_phase = np.unique(phases)
    unique_wave = np.unique(waves)
    magnitude = np.full((len(unique_phase), len(unique_wave)), np.nan)
    for wave_index, wave_i in enumerate(unique_wave):
        use = (waves == wave_i) & np.isfinite(phases) & np.isfinite(magnitudes)
        if not np.any(use):
            continue
        input_phase = phases[use]
        input_magnitude = magnitudes[use]
        phase_values = np.unique(input_phase)
        magnitude_values = np.array([
            np.nanmedian(input_magnitude[input_phase == value])
            for value in phase_values
        ])
        if len(phase_values) == 1:
            magnitude[:, wave_index] = magnitude_values[0]
        else:
            magnitude[:, wave_index] = np.interp(
                unique_phase, phase_values, magnitude_values)

    meta = {
        'source_kind': f'object_{photometry_type}',
        'reference': samples['object_name'],
        'phase_reference': phase_reference,
        'redshift': samples['redshift'],
        'photometry_type': photometry_type,
    }
    return unique_phase, unique_wave, magnitude, meta


def _phot_magnitude_grid(source, phase_reference, magnitude_key,
                         photometry_type, data_dir):
    """Load an irregular absolute-magnitude grid from a mesh or one object."""
    source_string = str(source)
    source_key = source_string.lower()
    is_mesh_path = source_key.endswith('.npz') and os.path.isfile(source_string)

    if source_key in ('peak', 'boom') or is_mesh_path:
        if is_mesh_path:
            mesh_path = source_string
            reference = os.path.splitext(os.path.basename(mesh_path))[0]
            reference_phase = phase_reference
        else:
            mesh_path = os.path.join(data_dir, f'{source_key}_mesh.npz')
            reference = source_key
            reference_phase = 'peak' if source_key == 'peak' else 'explosion'
        if not os.path.exists(mesh_path):
            raise FileNotFoundError(f'Mesh file not found: {mesh_path}')

        with np.load(mesh_path) as mesh:
            phase, wave, magnitude = _extract_mesh_axes(mesh, magnitude_key)
        meta = {
            'source_kind': 'mesh',
            'reference': reference,
            'phase_reference': reference_phase,
        }
        return phase, wave, magnitude, meta

    return _object_photometry_grid(
        source, phase_reference, magnitude_key, photometry_type, data_dir)


def _grid_from_absmag(phase, wave, absmag, wavelength_step=100.0,
                      wavelength_range=None, phase_range=None, mag_system='AB'):
    """Convert an irregular broad-band magnitude map to a uniform pseudo-SED."""
    phase = np.asarray(phase, dtype=float)
    wave = np.asarray(wave, dtype=float)
    absmag = np.asarray(absmag, dtype=float)
    phase_range = _validate_range(phase_range, 'phase_range')

    if absmag.shape != (len(phase), len(wave)):
        raise ValueError('absmag must have shape (len(phase), len(wave)).')

    phase_order = np.argsort(phase)
    wave_order = np.argsort(wave)
    phase = phase[phase_order]
    wave = wave[wave_order]
    absmag = absmag[np.ix_(phase_order, wave_order)]
    output_wave = _uniform_wave_grid(wave, wavelength_step, wavelength_range)

    output_phase = []
    output_flux = []
    for phase_i, magnitude_i in zip(phase, absmag):
        if phase_range is not None and not phase_range[0] <= phase_i <= phase_range[1]:
            continue
        finite = np.isfinite(wave) & np.isfinite(magnitude_i)
        if finite.sum() < 2:
            continue
        input_flux = absmag_to_flambda(magnitude_i[finite], wave[finite],
                                       mag_system=mag_system)
        output_phase.append(phase_i)
        output_flux.append(np.interp(output_wave, wave[finite], input_flux))

    if len(output_phase) == 0:
        raise ValueError('No usable phases remain after applying the requested ranges.')
    return (np.asarray(output_phase, dtype=float), output_wave,
            np.asarray(output_flux, dtype=float))


def _build_phot_grid(source, phase_reference='peak', magnitude_key='magnitude',
                     photometry_type='phot',
                     wavelength_step=100.0, wavelength_range=None, phase_range=None,
                     mag_system='AB', data_dir=data_dir):
    """Build a physical, uniform SNANA grid from photometric model products."""
    phase, wave, magnitude, meta = _phot_magnitude_grid(
        source, phase_reference, magnitude_key, photometry_type, data_dir)
    phase, wave, flux = _grid_from_absmag(
        phase, wave, magnitude, wavelength_step=wavelength_step,
        wavelength_range=wavelength_range, phase_range=phase_range,
        mag_system=mag_system)
    meta['flux_units'] = 'erg/s/cm^2/Angstrom at 10 pc'
    meta['magnitude_key'] = magnitude_key
    return phase, wave, flux, meta


def _read_spectrum_file(spec_file):
    """Read MJD, rest wavelength, and scaled flux from a processed spectrum."""
    spectrum = table.Table.read(spec_file, format='ascii')
    metadata = {}
    for comment in spectrum.meta.get('comments', []):
        if '=' in comment:
            key, value = comment.split('=', 1)
            metadata[key.strip().upper()] = value.strip()
    if 'MJD' not in metadata:
        raise ValueError(f'Processed spectrum has no MJD header: {spec_file}')
    if 'WAVE_UNITS' in metadata and metadata['WAVE_UNITS'].lower() != 'angstrom':
        raise ValueError(f'Processed spectrum wavelength units are not Angstrom: {spec_file}')

    wave = np.asarray(spectrum['Wavelength'], dtype=float)
    flux = np.asarray(spectrum['Flux'], dtype=float)
    return float(metadata['MJD']), wave, flux


def _resample_spectral_epochs(epochs, wavelength_step, wavelength_range=None,
                              phase_range=None):
    """Resample spectra onto one uniform rest-wavelength grid."""
    if len(epochs) == 0:
        raise ValueError('No usable spectral epochs were found.')

    phase_range = _validate_range(phase_range, 'phase_range')
    selected_epochs = [
        epoch for epoch in epochs
        if phase_range is None or phase_range[0] <= epoch[0] <= phase_range[1]
    ]
    if len(selected_epochs) == 0:
        raise ValueError('No spectral epochs remain after applying phase_range.')

    # Use the union so that every requested spectrum remains in the output.
    # Wavelengths outside an epoch's measured range are set to zero below.
    wave_min = min(np.nanmin(epoch[1]) for epoch in selected_epochs)
    wave_max = max(np.nanmax(epoch[1]) for epoch in selected_epochs)
    wave = _uniform_wave_grid(
        np.array([wave_min, wave_max]), wavelength_step, wavelength_range)

    grouped = {}
    for phase_i, input_wave, input_flux in selected_epochs:
        order = np.argsort(input_wave)
        input_wave = np.asarray(input_wave, dtype=float)[order]
        input_flux = np.asarray(input_flux, dtype=float)[order]
        unique_wave, unique_index = np.unique(input_wave, return_index=True)
        if len(unique_wave) < 2:
            continue
        resampled = np.interp(
            wave, unique_wave, input_flux[unique_index], left=0.0, right=0.0)
        grouped.setdefault(np.round(phase_i, 6), []).append(resampled)

    if len(grouped) == 0:
        raise ValueError('No spectral epochs remain after applying phase_range.')
    phase = np.array(sorted(grouped), dtype=float)
    flux = np.array([np.nanmedian(grouped[value], axis=0) for value in phase])
    return phase, wave, flux


def _build_spec_grid(source, phase_reference='peak', spectrum_column='Median',
                     wavelength_step=10.0, wavelength_range=None, phase_range=None,
                     data_dir=data_dir):
    """Build a uniform relative-flux grid from mean or processed spectra."""
    source_key = str(source).lower()
    epochs = []

    if source_key in ('peak', 'boom'):
        if source_key == 'peak':
            folder = 'peak_phases_unscaled'
            reference_phase = 'peak'
        else:
            folder = 'explosion_phases_scaled'
            reference_phase = 'explosion'
        pattern = os.path.join(data_dir, 'average_spectra', folder, '*.txt')
        spec_files = glob.glob(pattern)
        if len(spec_files) == 0:
            raise FileNotFoundError(f'No average spectra found in average_spectra/{folder}/.')

        for spec_file in spec_files:
            stem = os.path.splitext(os.path.basename(spec_file))[0]
            match = re.match(r'^(-?\d+(?:\.\d+)?)-(-?\d+(?:\.\d+)?)$', stem)
            if match is None:
                continue
            bin_min, bin_max = (float(value) for value in match.groups())
            average = table.Table.read(spec_file, format='ascii')
            if spectrum_column not in average.colnames:
                raise KeyError(f'Column "{spectrum_column}" is not present in {spec_file}.')
            flux_i = np.asarray(average[spectrum_column], dtype=float)
            wave_i = 3000.0 + 10.0 * np.arange(len(flux_i), dtype=float)
            epochs.append((0.5 * (bin_min + bin_max), wave_i, flux_i))

        meta = {
            'source_kind': 'average_spectra',
            'reference': source_key,
            'phase_reference': reference_phase,
            'spectrum_column': spectrum_column,
        }
    else:
        object_name = _normalize_object_name(source)
        spec_dir = os.path.join(data_dir, 'supernovae', object_name,
                                'processed_spectra')
        spec_files = sorted(glob.glob(os.path.join(spec_dir, '*.txt')))
        if len(spec_files) == 0:
            raise FileNotFoundError(
                f'No processed spectra found in {object_name}/processed_spectra/.')

        data_table = get_data_table(data_dir=data_dir)
        object_row = data_table[data_table['Name'] == object_name]
        if len(object_row) == 0:
            raise ValueError(f'Object "{object_name}" is not in sne_data.txt.')
        redshift = float(object_row['Redshift'][0])
        reference_mjd = float(object_row[
            'Peak' if phase_reference == 'peak' else 'Explosion'][0])

        for spec_file in spec_files:
            mjd, wave_i, flux_i = _read_spectrum_file(spec_file)
            finite = np.isfinite(wave_i) & np.isfinite(flux_i)
            if finite.sum() >= 2:
                phase_i = (mjd - reference_mjd) / (1.0 + redshift)
                epochs.append((phase_i, wave_i[finite], flux_i[finite]))

        meta = {
            'source_kind': 'processed_spectra',
            'reference': object_name,
            'phase_reference': phase_reference,
            'redshift': redshift,
        }

    phase, wave, flux = _resample_spectral_epochs(
        epochs, wavelength_step, wavelength_range=wavelength_range,
        phase_range=phase_range)
    meta['flux_units'] = 'relative'
    return phase, wave, flux, meta


def _normalize_spectral_grid(source, phase_reference, magnitude_key,
                             photometry_type, phase, wave, flux, mag_system,
                             data_dir):
    """Scale every relative spectrum to the matching photometric luminosity."""
    phot_phase, phot_wave, phot_flux, unused = _build_phot_grid(
        source, phase_reference=phase_reference, magnitude_key=magnitude_key,
        photometry_type=photometry_type,
        wavelength_step=100.0, wavelength_range=(wave.min(), wave.max()),
        mag_system=mag_system, data_dir=data_dir)

    scaled_flux = np.empty_like(flux, dtype=float)
    for index, phase_i in enumerate(phase):
        target_flux = np.array([
            np.interp(phase_i, phot_phase, phot_flux[:, wave_index])
            for wave_index in range(len(phot_wave))
        ])
        relative_flux = np.interp(phot_wave, wave, flux[index])
        valid = ((relative_flux > 0) & (target_flux > 0) &
                 np.isfinite(relative_flux) & np.isfinite(target_flux))
        if valid.sum() < 2:
            raise ValueError(f'Could not photometrically normalize the spectrum '
                             f'at phase {phase_i:.3f}.')
        scale = np.exp(np.nanmedian(np.log(target_flux[valid] /
                                           relative_flux[valid])))
        scaled_flux[index] = flux[index] * scale
    return scaled_flux


def _snana_event_context(source, phase_reference, photometry_type, data_dir):
    """Build header and coordinate metadata for a single SNANA event."""
    source_string = str(source)
    source_key = source_string.lower()
    is_mesh = source_key in ('peak', 'boom') or (
        source_key.endswith('.npz') and os.path.isfile(source_string))

    if is_mesh:
        if source_key.endswith('.npz'):
            reference = os.path.splitext(os.path.basename(source_string))[0]
        else:
            reference = source_key
        return {
            'snid': f'SLSNE_{reference}'.upper(),
            'reference': reference,
            'redshift': 0.0,
            'ra': 0.0,
            'dec': 0.0,
            'mwebv': 0.0,
            'phase_zero_mjd': 60000.0,
            'peak_mjd': 60000.0,
            'observer_frame': False,
            'phase_reference': ('peak' if source_key == 'peak'
                                else 'explosion' if source_key == 'boom'
                                else phase_reference),
            'photometry_type': 'mesh',
        }

    object_name, object_row, redshift, reference_mjd = _object_context(
        source, phase_reference, data_dir)
    use_observer_frame = photometry_type in ('phot', 'model')
    if use_observer_frame:
        phase_zero_mjd = reference_mjd
        peak_mjd = float(object_row['Peak'])
        event_redshift = redshift
    else:
        phase_zero_mjd = 60000.0
        peak_phase = ((float(object_row['Peak']) - reference_mjd) /
                      (1.0 + redshift))
        peak_mjd = phase_zero_mjd + peak_phase
        event_redshift = 0.0

    return {
        'snid': object_name,
        'reference': object_name,
        'redshift': event_redshift,
        'source_redshift': redshift,
        'ra': float(object_row['RA_deg']),
        'dec': float(object_row['DEC_deg']),
        'mwebv': float(object_row['EBV']),
        'phase_zero_mjd': phase_zero_mjd,
        'peak_mjd': peak_mjd,
        'observer_frame': use_observer_frame,
        'phase_reference': phase_reference,
        'photometry_type': photometry_type,
    }


def _filter_codes(labels):
    """Map arbitrary packaged filter descriptions to SNANA one-character IDs."""
    available = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789'
    unique_labels = list(dict.fromkeys(str(label) for label in labels))
    if len(unique_labels) > len(available):
        raise ValueError(
            f'This export needs {len(unique_labels)} filter identifiers, but '
            f'the SNANA one-character FLT field supports at most '
            f'{len(available)}.')
    mapping = {
        label: available[index] for index, label in enumerate(unique_labels)}
    return np.array([mapping[str(label)] for label in labels]), mapping


def _magnitude_to_fluxcal(magnitude, magnitude_error):
    """Convert AB magnitudes to SNANA FLUXCAL values at zeropoint 27.5."""
    magnitude = np.asarray(magnitude, dtype=float)
    magnitude_error = np.asarray(magnitude_error, dtype=float)
    fluxcal = 10 ** (0.4 * (27.5 - magnitude))
    fluxcal_error = (np.log(10.0) / 2.5) * fluxcal * magnitude_error
    return fluxcal, fluxcal_error


def _mesh_magnitude_error(source, magnitude_key, shape, data_dir):
    """Estimate a mesh uncertainty from its upper and lower envelopes."""
    source_string = str(source)
    source_key = source_string.lower()
    if source_key.endswith('.npz') and os.path.isfile(source_string):
        mesh_path = source_string
    else:
        mesh_path = os.path.join(data_dir, f'{source_key}_mesh.npz')

    try:
        with np.load(mesh_path) as mesh:
            if magnitude_key == 'magnitude':
                unused_phase, unused_wave, upper = _extract_mesh_axes(
                    mesh, 'upper')
                unused_phase, unused_wave, lower = _extract_mesh_axes(
                    mesh, 'lower')
                error = 0.5 * np.abs(upper - lower)
            else:
                unused_phase, unused_wave, center = _extract_mesh_axes(
                    mesh, 'magnitude')
                unused_phase, unused_wave, selected = _extract_mesh_axes(
                    mesh, magnitude_key)
                error = np.abs(selected - center)
    except (KeyError, ValueError):
        error = np.full(shape, 0.1)
    return np.where(np.isfinite(error) & (error > 0), error, 0.1)


def _snana_photometry_rows(source, phase_reference, magnitude_key,
                           photometry_type, wavelength_range, phase_range,
                           data_dir):
    """Create photometry rows and filter metadata for one SNANA event."""
    context = _snana_event_context(
        source, phase_reference, photometry_type, data_dir)
    source_string = str(source)
    source_key = source_string.lower()
    is_mesh = source_key in ('peak', 'boom') or (
        source_key.endswith('.npz') and os.path.isfile(source_string))

    if is_mesh:
        phase_axis, wave_axis, magnitude, unused_meta = _phot_magnitude_grid(
            source, phase_reference, magnitude_key, photometry_type, data_dir)
        magnitude_error = _mesh_magnitude_error(
            source, magnitude_key, magnitude.shape, data_dir)
        phases = np.repeat(phase_axis, len(wave_axis))
        rest_wave = np.tile(wave_axis, len(phase_axis))
        magnitude = magnitude.ravel()
        magnitude_error = magnitude_error.ravel()
        mjd = context['phase_zero_mjd'] + phases
        labels = np.tile(
            np.array([f'REST_{value:.2f}A' for value in wave_axis]),
            len(phase_axis))
    else:
        samples = _object_photometry_samples(
            source, phase_reference, magnitude_key, photometry_type, data_dir)
        phases = np.asarray(samples['phase'], dtype=float)
        rest_wave = np.asarray(samples['rest_wave'], dtype=float)
        magnitude = np.asarray(samples['event_ab'], dtype=float)
        magnitude_error = np.asarray(samples['magnitude_error'], dtype=float)
        labels = np.asarray(samples['labels'], dtype=str)
        if context['observer_frame']:
            mjd = np.asarray(samples['mjd'], dtype=float)
        else:
            mjd = context['phase_zero_mjd'] + phases

    valid = (np.isfinite(mjd) & np.isfinite(phases) &
             np.isfinite(rest_wave) & np.isfinite(magnitude) &
             np.isfinite(magnitude_error))
    if phase_range is not None:
        valid &= ((phases >= phase_range[0]) & (phases <= phase_range[1]))
    if wavelength_range is not None:
        valid &= ((rest_wave >= wavelength_range[0]) &
                  (rest_wave <= wavelength_range[1]))
    if not np.any(valid):
        raise ValueError('No usable photometry remains after applying the '
                         'requested ranges.')

    mjd = mjd[valid]
    rest_wave = rest_wave[valid]
    magnitude = magnitude[valid]
    magnitude_error = magnitude_error[valid]
    labels = labels[valid]
    filter_code, mapping = _filter_codes(labels)
    fluxcal, fluxcal_error = _magnitude_to_fluxcal(
        magnitude, magnitude_error)

    order = np.lexsort((filter_code, mjd))
    rows = []
    for index in order:
        rows.append({
            'mjd': mjd[index],
            'filter': filter_code[index],
            'fluxcal': fluxcal[index],
            'fluxcal_error': fluxcal_error[index],
            'magnitude': magnitude[index],
            'magnitude_error': magnitude_error[index],
        })
    filter_map = {
        code: label for label, code in mapping.items()}
    return rows, filter_map, context


def _snana_spectral_epochs(phase, wave, flux, context, physical_flux,
                           error_fraction):
    """Convert a rest-frame spectral grid to SNANA spectrum blocks."""
    error_fraction = float(error_fraction)
    if not np.isfinite(error_fraction) or error_fraction <= 0:
        raise ValueError('spectrum_error_fraction must be finite and positive.')

    if context['observer_frame']:
        source_redshift = context['source_redshift']
        output_wave = wave * (1.0 + source_redshift)
        output_mjd = (context['phase_zero_mjd'] +
                      phase * (1.0 + source_redshift))
        if physical_flux:
            distance_pc = calc_DL(source_redshift)
            output_flux = (flux * (10.0 / distance_pc) ** 2 /
                           (1.0 + source_redshift))
        else:
            output_flux = flux
    else:
        output_wave = wave
        output_mjd = context['phase_zero_mjd'] + phase
        output_flux = flux

    midpoints = 0.5 * (output_wave[:-1] + output_wave[1:])
    edges = np.concatenate((
        [output_wave[0] - (midpoints[0] - output_wave[0])],
        midpoints,
        [output_wave[-1] + (output_wave[-1] - midpoints[-1])],
    ))
    epochs = []
    for mjd_i, flux_i in zip(output_mjd, output_flux):
        scale = np.nanmax(np.abs(flux_i))
        floor = max(scale * 1e-12, np.finfo(float).tiny)
        error_i = np.maximum(np.abs(flux_i) * error_fraction, floor)
        epochs.append({
            'mjd': mjd_i,
            'wave_min': edges[:-1],
            'wave_max': edges[1:],
            'flux': flux_i,
            'flux_error': error_i,
        })
    return epochs


def _write_snana_event(data_path, photometry_rows, filter_map, spectra,
                       context, data_type, physical_flux, overwrite):
    """Write photometry and spectra together in one SNANA ASCII event file."""
    mode = 'w' if overwrite else 'x'
    filter_string = ''.join(filter_map) if filter_map else 'NONE'
    flux_note = ('physical flux' if physical_flux
                 else 'relative spectral flux')
    lines = [
        '# Generated by slsne.utils.make_snana',
        f'# SOURCE = {context["reference"]}',
        f'# DATA_TYPE = {data_type}',
        f'# PHASE_REFERENCE = {context["phase_reference"]}',
        f'# PHOTOMETRY_TYPE = {context["photometry_type"]}',
        f'# SPECTRAL_SCALE = {flux_note}',
        'SURVEY: SLSNE',
        f'SNID: {context["snid"]}',
        f'FILTERS: {filter_string}',
        f'RA: {context["ra"]:.8f}',
        f'DEC: {context["dec"]:.8f}',
        f'MWEBV: {context["mwebv"]:.6f}',
        f'REDSHIFT_HELIO: {context["redshift"]:.8f} +- 0.0',
        f'REDSHIFT_FINAL: {context["redshift"]:.8f} +- 0.0',
        f'PEAKMJD: {context["peak_mjd"]:.6f}',
    ]
    for code, label in filter_map.items():
        clean_label = re.sub(r'\s+', '_', str(label))
        lines.append(f'# FILTER_MAP {code} = {clean_label}')
    lines.extend([
        '',
        f'NOBS: {len(photometry_rows)}',
        'NVAR: 7',
        'VARLIST: MJD FLT FIELD FLUXCAL FLUXCALERR MAG MAGERR',
    ])
    for row in photometry_rows:
        lines.append(
            f'OBS: {row["mjd"]:.6f} {row["filter"]} VOID '
            f'{row["fluxcal"]:.8e} {row["fluxcal_error"]:.8e} '
            f'{row["magnitude"]:.6f} {row["magnitude_error"]:.6f}')
    lines.extend(['END_PHOTOMETRY:', ''])

    if spectra:
        lines.extend([
            f'NSPECTRA: {len(spectra)}',
            'NVAR_SPEC: 4',
            'VARNAMES_SPEC: LAMMIN LAMMAX FLAM FLAMERR',
            '',
        ])
        for spectrum_id, spectrum in enumerate(spectra, start=1):
            lines.extend([
                f'SPECTRUM_ID: {spectrum_id}',
                f'SPECTRUM_MJD: {spectrum["mjd"]:.6f}',
                'SPECTRUM_TEXPOSE: 0.0',
                f'SPECTRUM_NLAM: {len(spectrum["flux"])}',
            ])
            for wave_min, wave_max, flux, flux_error in zip(
                    spectrum['wave_min'], spectrum['wave_max'],
                    spectrum['flux'], spectrum['flux_error']):
                lines.append(
                    f'SPEC: {wave_min:.4f} {wave_max:.4f} '
                    f'{flux:.8e} {flux_error:.8e}')
            lines.extend(['END_SPECTRUM:', ''])
    lines.extend(['END:', ''])

    with open(data_path, mode) as data_file:
        data_file.write('\n'.join(lines))


def _write_sed_info(info_path, data_filename, phase, wave, meta, data_type,
                    flux_scale, physical_flux, overwrite):
    """Write the current SNANA SIMSED ``SED.INFO`` control file."""
    mode = 'w' if overwrite else 'x'
    phase_reference = meta.get('phase_reference', 'unknown')
    flux_note = ('erg/s/cm^2/Angstrom at 10 pc'
                 if physical_flux else 'relative; not absolutely calibrated')
    lines = [
        '# Generated by slsne.utils.make_snana',
        f'# SOURCE: {meta.get("reference", "")}',
        f'# SOURCE_KIND: {meta.get("source_kind", "")}',
        f'# DATA_TYPE: {data_type}',
        f'# PHASE_REFERENCE: {phase_reference}',
        f'# PHASE_RANGE_DAYS: {phase.min():.6f} {phase.max():.6f}',
        f'# WAVELENGTH_STEP_ANGSTROM: {np.median(np.diff(wave)):.6f}',
        f'# FLUX_UNITS: {flux_note}',
        f'# APPLIED_FLUX_SCALE: {flux_scale:.8g}',
        '# FLUX_SCALE below is 1 because APPLIED_FLUX_SCALE is already in the data.',
        'FLUX_SCALE: 1.0',
        f'RESTLAMBDA_RANGE: {wave.min():.6f} {wave.max():.6f}',
        '# Preserve the phase origin supplied by this package.',
        'OPTMASK_T0SHIFT_PEAKMAG: 0',
        'NPAR: 1',
        'PARNAMES: SLSN_INDEX',
        f'SED: {data_filename} 1',
        '',
    ]
    with open(info_path, mode) as info_file:
        info_file.write('\n'.join(lines))


def make_snana(source='peak', data_type='phot', output_dir='.', model_name=None,
               phase_reference='peak', photometry_type='phot',
               lc_type=None, magnitude_key='magnitude',
               spectrum_column='Median',
               output_format='snana', wavelength_step=None,
               wavelength_range=None, phase_range=None,
               normalize_spectra=True, spectrum_error_fraction=0.1,
               clip_negative=True, flux_scale=1.0, mag_system='AB',
               write_info=None, overwrite=False, data_dir=data_dir,
               verbose=True):
    """
    Export SLSNe photometry and/or spectroscopy in a SNANA format.

    By default, this function writes one SNANA event ``.dat`` file. Its
    ``OBS:`` table contains photometry and its optional ``SPEC:`` blocks
    contain every requested spectral epoch in the same file.

    ``output_format='simsed'`` instead writes a simulation model: a uniform
    three-column rest-frame time series plus the separate ``SED.INFO`` index
    required by SNANA's SIMSED convention. That numeric grid can also be read
    by ``sncosmo.read_griddata_ascii`` and passed to
    ``sncosmo.TimeSeriesSource``.

    Parameters
    ----------
    source : str, default 'peak'
        ``'peak'`` for ``peak_mesh.npz`` / ``peak_phases_unscaled``,
        ``'boom'`` for ``boom_mesh.npz`` / ``explosion_phases_scaled``, an
        object name such as ``'2015bn'`` or ``'SN2015bn'``, or, for
        photometric output only, a path to a compatible ``.npz`` mesh.
    data_type : {'phot', 'spec', 'both'}, default 'phot'
        Export photometry, spectroscopy, or both. ``'photometry'`` and
        ``'spectroscopy'`` are accepted aliases. ``'both'`` is available for
        the single-file SNANA event format.
    output_dir : str, default '.'
        Directory in which output is written.
    model_name : str, default None
        Base name of the ``.dat`` file. A descriptive name is generated when
        omitted.
    phase_reference : {'peak', 'explosion'}, default 'peak'
        Phase zero for an individual object or custom mesh. The packaged peak
        and boom means retain their inherent peak and explosion origins.
    photometry_type : {'phot', 'model', 'rest'}, default 'phot'
        Individual-object light curve selected in the same fashion as
        :func:`get_lc`: observed photometry, observer-frame MOSFiT model, or
        rest-frame MOSFiT model. Observed photometry is the default. This also
        selects the luminosity scale used to normalize spectra.
    lc_type : {'phot', 'model', 'rest'} or None, default None
        Alias for ``photometry_type``, matching the argument name used by
        :func:`get_lc`.
    magnitude_key : {'magnitude', 'upper', 'lower'}, default 'magnitude'
        Mean or envelope realization for a mesh, model, or rest light curve.
        Observed ``phot`` data only support ``'magnitude'``.
    spectrum_column : str, default 'Median'
        Column from average-spectra files, for example ``'Median'``,
        ``'Percentile16'``, or ``'Percentile84'``.
    output_format : {'snana', 'simsed'}, default 'snana'
        ``'snana'`` writes one observational-style event file. ``'simsed'``
        writes the SNANA simulation-model grid and its required ``SED.INFO``.
    wavelength_step : float, default None
        Uniform spectral or SIMSED spacing in Angstrom. Defaults to 100 for
        photometric pseudo-SEDs and 10 when spectroscopy is requested.
    wavelength_range : (float, float), default None
        Optional inclusive rest-wavelength limits in Angstrom.
    phase_range : (float, float), default None
        Optional inclusive rest-frame phase limits in days.
    normalize_spectra : bool, default True
        Put relative spectra on the selected photometry's physical luminosity
        scale. Disable only for shape-based work.
    spectrum_error_fraction : float, default 0.1
        Fractional uncertainty assigned to spectral bins because the packaged
        processed/mean products do not contain homogeneous calibrated errors.
    clip_negative : bool, default True
        Replace negative spectral fluxes with zero.
    flux_scale : float, default 1.0
        Positive factor applied once to spectral or SIMSED flux values.
    mag_system : str, default 'AB'
        Magnitude system of mean/rest absolute-magnitude products. Only
        ``'AB'`` is supported. Observed Vega data are converted to AB using
        their packaged Jy zeropoints.
    write_info : bool or None, default None
        SIMSED only. ``None`` writes the required ``SED.INFO``; False writes
        just the numeric grid. It cannot be enabled for single-file output.
    overwrite : bool, default False
        Replace existing output files when True.
    data_dir : str
        Reference-data directory. Defaults to the packaged data.
    verbose : bool, default True
        Print a concise output summary.

    Returns
    -------
    data_path : str
        Absolute path to the generated ``.dat`` file.

    Notes
    -----
    Photometric SIMSED output is a pseudo-SED interpolated through broad-band
    central wavelengths. An individual observed light curve is interpolated
    in time per band before that conversion. A spectrum outside the selected
    photometry's phase coverage uses the nearest boundary photometry for its
    normalization.

    A single SNANA event file is data, not a source model. Use SIMSED output
    when the file will be supplied to SNANA as ``GENMODEL`` or loaded as an
    SNCosmo ``TimeSeriesSource``.
    """
    data_type_aliases = {
        'phot': 'phot',
        'photometry': 'phot',
        'spec': 'spec',
        'spectroscopy': 'spec',
        'both': 'both',
    }
    try:
        data_type = data_type_aliases[str(data_type).lower()]
    except KeyError:
        raise ValueError('data_type must be "phot", "photometry", "spec", '
                         '"spectroscopy", or "both".')

    output_format_aliases = {
        'snana': 'snana',
        'data': 'snana',
        'event': 'snana',
        'simsed': 'simsed',
        'model': 'simsed',
    }
    try:
        output_format = output_format_aliases[str(output_format).lower()]
    except KeyError:
        raise ValueError('output_format must be "snana" or "simsed".')
    if output_format == 'simsed' and data_type == 'both':
        raise ValueError('data_type="both" is only available for the '
                         'single-file SNANA event format.')

    phase_reference = str(phase_reference).lower()
    if phase_reference == 'boom':
        phase_reference = 'explosion'
    if phase_reference not in ('peak', 'explosion'):
        raise ValueError('phase_reference must be "peak" or "explosion".')

    if lc_type is not None:
        lc_type = str(lc_type).lower()
        if (str(photometry_type).lower() != 'phot' and
                str(photometry_type).lower() != lc_type):
            raise ValueError('photometry_type and lc_type select different '
                             'light curves.')
        photometry_type = lc_type
    photometry_type = str(photometry_type).lower()
    if photometry_type not in ('phot', 'model', 'rest'):
        raise ValueError('photometry_type must be "phot", "model", or "rest".')

    wavelength_range = _validate_range(wavelength_range, 'wavelength_range')
    phase_range = _validate_range(phase_range, 'phase_range')
    if wavelength_step is None:
        wavelength_step = 100.0 if data_type == 'phot' else 10.0
    wavelength_step = float(wavelength_step)
    if not np.isfinite(wavelength_step) or wavelength_step <= 0:
        raise ValueError('wavelength_step must be finite and positive.')

    flux_scale = float(flux_scale)
    if not np.isfinite(flux_scale) or flux_scale <= 0:
        raise ValueError('flux_scale must be finite and positive.')

    if write_info is None:
        write_info = output_format == 'simsed'
    else:
        write_info = bool(write_info)
    if output_format == 'snana' and write_info:
        raise ValueError('write_info=True is only valid with '
                         'output_format="simsed"; SNANA event output is one '
                         'self-contained file.')

    source_key = str(source).lower()
    if model_name is None:
        if source_key.endswith('.npz'):
            source_name = os.path.splitext(os.path.basename(str(source)))[0]
        elif source_key in ('peak', 'boom'):
            source_name = source_key
        else:
            source_name = _normalize_object_name(source)
        model_name = f'slsne_{source_name}_{data_type}'
    model_name = str(model_name)
    if not re.match(r'^[A-Za-z0-9][A-Za-z0-9_.-]*$', model_name):
        raise ValueError('model_name may contain only letters, numbers, ".", '
                         '"_", and "-".')

    output_dir = os.path.abspath(os.fspath(output_dir))
    os.makedirs(output_dir, exist_ok=True)
    data_filename = f'{model_name}.dat'
    data_path = os.path.join(output_dir, data_filename)
    info_path = os.path.join(output_dir, 'SED.INFO')
    output_paths = [data_path]
    if output_format == 'simsed' and write_info:
        output_paths.append(info_path)
    if not overwrite:
        existing = [path for path in output_paths if os.path.exists(path)]
        if existing:
            raise FileExistsError(f'Output file already exists: {existing[0]}')

    photometry_rows = []
    filter_map = {}
    context = None
    if output_format == 'snana' and data_type in ('phot', 'both'):
        photometry_rows, filter_map, context = _snana_photometry_rows(
            source, phase_reference, magnitude_key, photometry_type,
            wavelength_range, phase_range, data_dir)

    phase = wave = flux = meta = None
    physical_flux = True
    need_spectral_grid = (
        data_type == 'spec' or data_type == 'both' or
        (output_format == 'simsed' and data_type == 'phot'))
    if need_spectral_grid:
        if data_type == 'phot':
            phase, wave, flux, meta = _build_phot_grid(
                source, phase_reference=phase_reference,
                photometry_type=photometry_type,
                magnitude_key=magnitude_key, wavelength_step=wavelength_step,
                wavelength_range=wavelength_range, phase_range=phase_range,
                mag_system=mag_system, data_dir=data_dir)
        else:
            if source_key.endswith('.npz'):
                raise ValueError('A mesh path can only be used with '
                                 'data_type="phot".')
            phase, wave, flux, meta = _build_spec_grid(
                source, phase_reference=phase_reference,
                spectrum_column=spectrum_column,
                wavelength_step=wavelength_step,
                wavelength_range=wavelength_range, phase_range=phase_range,
                data_dir=data_dir)
            if normalize_spectra:
                flux = _normalize_spectral_grid(
                    source, phase_reference, magnitude_key, photometry_type,
                    phase, wave, flux, mag_system, data_dir)
                meta['flux_units'] = 'erg/s/cm^2/Angstrom at 10 pc'
            else:
                physical_flux = False
            if clip_negative:
                flux = np.maximum(flux, 0.0)

        flux = np.asarray(flux, dtype=float) * flux_scale
        if len(phase) < 1 or len(wave) < 2:
            raise ValueError(
                'The output grid requires at least one phase and two wavelengths.')
        if not np.all(np.diff(phase) > 0):
            raise ValueError('Output phases must be strictly increasing.')
        if not np.allclose(
                np.diff(wave), wavelength_step, rtol=0.0, atol=1e-8):
            raise ValueError('Output wavelengths are not uniformly spaced.')
        if flux.shape != (len(phase), len(wave)):
            raise ValueError(
                'Flux shape does not match the phase and wavelength axes.')
        if not np.all(np.isfinite(flux)):
            raise ValueError('Output flux contains non-finite values.')

    if output_format == 'snana':
        if context is None:
            context = _snana_event_context(
                source, phase_reference, photometry_type, data_dir)
        spectra = []
        if data_type in ('spec', 'both'):
            spectra = _snana_spectral_epochs(
                phase, wave, flux, context, physical_flux,
                spectrum_error_fraction)
        _write_snana_event(
            data_path, photometry_rows, filter_map, spectra, context,
            data_type, physical_flux, overwrite)
    else:
        mode = 'w' if overwrite else 'x'
        with open(data_path, mode) as data_file:
            for phase_i, flux_i in zip(phase, flux):
                for wave_i, value_i in zip(wave, flux_i):
                    data_file.write(
                        f'{phase_i:12.6f} {wave_i:12.4f} '
                        f'{value_i:.8e}\n')
        if write_info:
            _write_sed_info(
                info_path, data_filename, phase, wave, meta, data_type,
                flux_scale, physical_flux, overwrite)

    if verbose:
        if output_format == 'snana':
            print(f'Wrote single-file SNANA event: {data_path}')
            print(f'  photometry rows: {len(photometry_rows)}')
            print(f'  spectral epochs: {len(spectra)}')
        else:
            print(f'Wrote SNANA SIMSED spectral time series: {data_path}')
            print(f'  phases: {len(phase)} '
                  f'({phase.min():.2f} to {phase.max():.2f} days)')
            print(f'  wavelengths: {len(wave)} ({wave.min():.1f} to '
                  f'{wave.max():.1f} Angstrom; '
                  f'{wavelength_step:g} Angstrom bins)')
            if write_info:
                print(f'  SIMSED metadata: {info_path}')

    return data_path
