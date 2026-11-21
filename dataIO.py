
import os
import re
import numpy as np


def load_3ds(data_path):
    with open(data_path, "rb") as stream:
        metadata = parse_metadata(stream)
        nx, ny = metadata["grid_dim"]
        points = metadata["points"]
        nparams = metadata["num_parameters"]
        n_channels = len(metadata["channels"])
        if min(nx, ny, points) < 1 or nparams < 0 or n_channels < 1:
            raise ValueError(f"{data_path}: invalid grid dimensions or channel counts.")
        record_size = nparams + points * n_channels
        expected = nx * ny * record_size
        values = np.fromfile(stream, dtype=">f4", count=expected)
        if values.size != expected:
            raise ValueError(
                f"{data_path}: truncated data; expected {expected} floats, got {values.size}."
            )
    records = values.reshape(ny, nx, record_size)
    parameters = records[:, :, :nparams]
    data = records[:, :, nparams:].reshape(ny, nx, n_channels, points).transpose(0, 1, 3, 2)
    return data, metadata, parameters

def parse_metadata(f):
    metadata = {}

    while True:
        line = f.readline()
        if line == b"":
            raise ValueError("missing :HEADER_END: marker")
        line = line.decode().strip()
        if line == ':HEADER_END:':
            break

        # Key-value pairs are separated by '='
        # This code splits them at the '=' 
        # removes quotes around values, replaces space with _
        if '=' not in line:
            continue
        key, val = line.split('=', 1)
        key = key.lower().replace(' ', '_')
        val = val.strip().strip('"')

        # Grid Size --> grid_dim
        if key == 'grid_dim':
            metadata['grid_dim'] = tuple(int(x.strip()) for x in val.split('x'))

        # Parses semi-colon separated floats to vector
        elif key == 'grid_settings':
            metadata['grid_settings'] = [float(x) for x in val.split(';')]

        # Puts experiment parameters into list format
        elif key in ('fixed_parameters', 'experiment_parameters', 'channels'):
            metadata[key] = [x.strip() for x in val.split(';')]

        elif key == '#_parameters_(4_byte)':
            metadata['num_parameters'] = int(val)

        elif key == 'experiment_size_(bytes)':
            metadata['experiment_size'] = int(val)

        elif key == 'points':
            metadata['points'] = int(val)

        elif key == 'delay_before_measuring_(s)':
            metadata['measurement_delay'] = float(val)

        # Normalizes any unexpected keys
        else:
            key = re.sub(r'[^a-z0-9_]', '_', key.lower())
            key = key.strip('_')
            metadata[key] = val.strip()

    return metadata

def find_channel_index(channels, prefix):
    """Find first channel that starts with the given prefix."""
    for i, channel in enumerate(channels):
        if channel.startswith(prefix):
            return i
    raise ValueError(f"No channel starting with '{prefix}' found")

def load_data(data_path=None, data_dir=None, DATA_NAME=None):
    target_path = data_path if data_path is not None else DATA_NAME
    if target_path is None:
        raise ValueError("A file path or file name must be provided to load_data.")
    if data_dir is not None:
        target_path = os.path.join(data_dir, target_path)

    data, metadata, parameters = load_3ds(target_path)

    map_index = find_channel_index(metadata['channels'], "LI Demod 1 X")
    topo_index = find_channel_index(metadata['channels'], "Z ")  
    bias_index = find_channel_index(metadata['channels'], "Bias ")
    x_index = find_channel_index(metadata['channels'], "X (m)")
    y_index = find_channel_index(metadata['channels'], "Y (m)")

    TOPO = data[:, :, 0, topo_index] * 1e9
    topo_std = np.std(TOPO, axis=1, keepdims=True)
    TOPO = (TOPO - np.mean(TOPO, axis=1, keepdims=True)) / np.where(topo_std == 0, 1.0, topo_std)

    DATA = data[:, :, :, map_index] * 1e9
    BIAS = data[0, 0, :, bias_index]
    X = data[0, :, 0, x_index]
    Y = data[:, 0, 0, y_index]
    print("X Span:", (X.max() - X.min()) * 1e9)
    print("Y Span:", (Y.max() - Y.min()) * 1e9)
    print("Voltage:", BIAS.min(), " to ", BIAS.max())

    return TOPO, DATA, BIAS, X, Y