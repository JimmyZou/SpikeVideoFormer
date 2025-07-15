import yaml
import types


def parse_yaml_config(config_pth):
    print("Loading config from {}".format(config_pth))
    _config = yaml.load(open(config_pth), Loader=yaml.SafeLoader)
    config = types.SimpleNamespace(**_config)
    return config


def print_config(config):
    _config = vars(config)
    max_length = max([len(k) for k, _ in _config.items()])
    for k, v in _config.items():
        print(" " * (max_length - len(k)) + k + ": " + str(v))
