import os.path
import yaml


def get_config(config_file='base.yaml'):
    with open('./config/base.yaml', 'r') as base_file:
        base_config = yaml.safe_load(base_file)

    with open(os.path.join('./config', config_file), 'r') as config_file:
        config_override = yaml.safe_load(config_file)

    def merge_configs(base, override):
        for key, value in override.items():
            if isinstance(value, dict) and key in base:
                base[key] = merge_configs(base[key], value)
            else:
                base[key] = value
        return base

    config = merge_configs(base_config, config_override)
    return config