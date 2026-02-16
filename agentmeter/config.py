class Config:
    def __init__(self):
        self.api_key: str = ""
        self.endpoint: str = "https://api.edesto.com"
        self.flush_interval: float = 5.0
        self.max_batch_size: int = 100
        self.enabled: bool = True
        self.debug: bool = False

    def update(self, **kwargs) -> None:
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)


_global_config = Config()
