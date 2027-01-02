from pathlib import Path

import nonebot_plugin_localstore as store
import ujson as json

config_path: Path = store.get_plugin_config_dir()


class ConfigParser:
    def __init__(self):
        self.filepath = Path(config_path / "config.json")
        self.config = self.parse_config()

    def parse_config(self):
        """Parse the JSON configuration file and return the configuration dictionary."""
        try:
            with open(self.filepath, encoding="utf-8") as file:
                config = json.load(file)
            return config
        except FileNotFoundError:
            # Create a new configuration file with default values
            config = {
                "max_group_history": 10,
                "max_user_history": 8,
                "max_retry_times": 3,
                "user_history_expire_seconds": 600,
                "cd_seconds": 120,
                "search_api": "your api",
                "fastai_enabled": False,
                "safeguards_enabled": True,
                "group_gate_mode": "auto",
                "emotions_enabled": False,
                "emotion_rate": 0.1,
                "emotions_dir": "absolute path",
                "image_cache_prefetch": True,
                "image_cache_workers": 4,
                "image_cache_queue_size": 64,
                "image_cache_per_group_pending": 8,
                "image_cache_max_image_bytes": 10 * 1024 * 1024,
                "image_cache_max_bytes": 256 * 1024 * 1024,
                "image_cache_download_timeout": 15,
                "image_cache_max_records_per_user": 20,
                "image_cache_expire_seconds": 3600,
                "fetch_recent_images_default_limit": 6,
                "fetch_recent_images_max_limit": 10,
                "fetch_recent_images_max_rounds": 3,
                "gif_input_max_frames": 9,
                "gif_input_max_sheet_edge": 1536,
                "gif_output_max_bytes": 5 * 1024 * 1024,
                "vertex_image_generation": {
                    "enabled": False,
                    "credential_env": "VERTEX_AI_API_KEY",
                    "credential_file": "",
                    "allowed_group_ids": [],
                },
            }
            with open(self.filepath, "w", encoding="utf-8") as file:
                json.dump(config, file, indent=4, ensure_ascii=False)
            return config

    def get_config(self, key):
        """Get the value of a configuration item by key."""
        return self.config.get(key)


config_parser = ConfigParser()
