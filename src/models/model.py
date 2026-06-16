import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras import Model as kModel

class STAQFModels:
    """
    Adapted from the ST-AQF repository.
    Contains hardcoded encoder-decoder architectures for Spatio-Temporal forecasting.
    """
    
    def __init__(self, n_x, n_y, n_v, grid_shape, n_weather_features=8, act_out='linear',
                 loss='mse', metrics=['mae', 'mse'], lr=0.001):
        """
        Args:
            n_x (int): Number of input timesteps (e.g., 24 past hours).
            n_y (int): Number of output forecast horizons (e.g., 6 future hours).
            n_v (int): Number of target variables/pollutants (e.g., 3 -> PM2.5, NO2, O3).
            grid_shape (tuple): The (height, width) of the spatial matrix. Must be even integers.
            n_weather_features (int): Number of exogenous weather variables.
        """
        self.n_x = n_x
        self.n_y = n_y
        self.n_v = n_v
        self.grid_shape = grid_shape
        self.n_weather_features = n_weather_features
        self.act_out = act_out
        self.loss = loss
        self.metrics = metrics
        self.lr = lr

        # 🔴 Guardrail: Ensure grid dimensions are even for symmetric downsampling/upsampling
        if grid_shape[0] % 2 != 0 or grid_shape[1] % 2 != 0:
            raise ValueError(f"grid_shape dimensions must be even numbers. Received: {grid_shape}")

        self.models_d = {
            'ST-AQF': self._build_st_aqf,
            'ST-AQF-star': self._build_st_aqf_star,
            'LSTM-Baseline': self._build_lstm,
            'Persistence': self._build_persistence # 🟢 Restored Baseline
        }

    def get_model(self, mod_name='ST-AQF'):
        """Returns the compiled TensorFlow model by name."""
        if mod_name in self.models_d:
            return self.models_d[mod_name]()
        raise ValueError(f"Model {mod_name} not found! Available: {list(self.models_d.keys())}")

    @staticmethod
    def load_model(filepath):
        """🟢 Restored utility for the FastAPI inference layer."""
        return models.load_model(filepath)

    def _compile_model(self, model):
        """Compiles the model with the Adam optimizer."""
        opt = optimizers.Adam(learning_rate=self.lr)
        model.compile(optimizer=opt, loss=self.loss, metrics=self.metrics)

    # ---------------------------------------------------------
    # Core Architecture 1: Pure Spatio-Temporal (Pollutants Only)
    # ---------------------------------------------------------
    def _build_st_aqf(self):
        input_maps = layers.Input(shape=(self.n_x, *self.grid_shape, self.n_v), name='time_series')
        
        # Spatial-Temporal Feature Extraction
        x0 = layers.ConvLSTM2D(filters=8, kernel_size=(3, 3), padding='same', return_sequences=False)(input_maps)
        x0 = layers.MaxPool2D((2, 2))(x0) # Halves spatial dimensions perfectly
        x0 = layers.Flatten()(x0)

        # Dense Bottleneck
        target_rows = self.grid_shape[0] // 2
        target_cols = self.grid_shape[1] // 2
        
        x3 = layers.Dense(self.n_y * target_rows * target_cols * self.n_v)(x0)
        x3 = layers.Reshape((self.n_y, target_rows, target_cols, self.n_v))(x3)
        
        # 🔴 Fixed: Spatiotemporal Upsampling (Decoder)
        # strides=(1, 2, 2) doubles H and W, while leaving the time dimension (1) unchanged.
        x3 = layers.Conv3DTranspose(
            filters=self.n_v, 
            kernel_size=(1, 3, 3), 
            strides=(1, 2, 2), 
            padding='same',
            activation=self.act_out
        )(x3)

        model = kModel(inputs=[input_maps], outputs=x3, name='ST-AQF')
        self._compile_model(model)
        return model

    # ---------------------------------------------------------
    # Core Architecture 2: Advanced Exogenous (Pollutants + Weather + Time)
    # ---------------------------------------------------------
    def _build_st_aqf_star(self):
        # 1. Spatial Inputs
        input_maps = layers.Input(shape=(self.n_x, *self.grid_shape, self.n_v), name='time_series')
        x0 = layers.ConvLSTM2D(filters=8, kernel_size=(3, 3), padding='same', return_sequences=False)(input_maps)
        x0 = layers.MaxPool2D((2, 2))(x0)
        x0 = layers.Flatten()(x0)

        # 2. Temporal Metadata Inputs
        features = layers.Input(shape=(8, ), name='time')
        x1 = layers.Dense(64, activation='relu')(features)

        # 3. 🟡 Fixed: Parameterized Weather Inputs
        weather = layers.Input(shape=(self.n_x, self.n_weather_features), name='weather')
        x2 = layers.LSTM(64)(weather)

        # 4. Fusion Layer
        x3 = layers.Concatenate()([x0, x1, x2])
        
        # 5. Bottleneck & Decoder
        target_rows = self.grid_shape[0] // 2
        target_cols = self.grid_shape[1] // 2
        
        x3 = layers.Dense(self.n_y * target_rows * target_cols * self.n_v)(x3)
        x3 = layers.Reshape((self.n_y, target_rows, target_cols, self.n_v))(x3)
        
        # 🟡 Fixed: Activation added. 🔴 Fixed: Strides implemented.
        x3 = layers.Conv3DTranspose(
            filters=self.n_v, 
            kernel_size=(1, 3, 3), 
            strides=(1, 2, 2), 
            padding='same',
            activation=self.act_out 
        )(x3)

        model = kModel(inputs=[input_maps, features, weather], outputs=x3, name='ST-AQF-star')
        self._compile_model(model)
        return model

    # ---------------------------------------------------------
    # Baseline: Simple LSTM
    # ---------------------------------------------------------
    def _build_lstm(self):
        input_maps = layers.Input(shape=(self.n_x, *self.grid_shape, self.n_v), name='time_series')
        x0 = layers.Reshape((self.n_x, self.grid_shape[0] * self.grid_shape[1] * self.n_v))(input_maps)
        
        x3 = layers.LSTM(64, return_sequences=False)(x0)
        x3 = layers.Dense(32, activation='relu')(x3)
        
        x3 = layers.Dense(self.n_y * self.grid_shape[0] * self.grid_shape[1] * self.n_v)(x3)
        x3 = layers.Reshape((self.n_y, self.grid_shape[0], self.grid_shape[1], self.n_v))(x3)
        
        model = kModel(inputs=[input_maps], outputs=x3, name='LSTM-Baseline')
        self._compile_model(model)
        return model

    # ---------------------------------------------------------
    # Baseline: Persistence (Do-Nothing Metric)
    # ---------------------------------------------------------
    def _build_persistence(self):
        """🟢 Restored Baseline model: Repeats the last known frame for all future horizons."""
        input_maps = layers.Input(shape=(self.n_x, *self.grid_shape, self.n_v), name='time_series')
        
        # Extract the final timestep: shape becomes (batch, 1, H, W, n_v)
        last_frame = input_maps[:, -1:, :, :, :]
        
        # Tile it n_y times along the temporal axis
        x3 = tf.tile(last_frame, multiples=[1, self.n_y, 1, 1, 1])
        
        model = kModel(inputs=[input_maps], outputs=x3, name='Persistence-Baseline')
        self._compile_model(model)
        return model