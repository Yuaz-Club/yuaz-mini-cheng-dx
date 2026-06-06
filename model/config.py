from transformers import PretrainedConfig


class YUAZConfig(PretrainedConfig):
    model_type = "yuaz"

    def __init__(
            self,
            dropout: float = 0.1,
            bos_token_id: int = 1,
            eos_token_id: int = 2,
            pad_token_id: int = 0,
            unk_token_id: int = 3,
            hidden_act: str = 'silu',
            hidden_size: int = 1792,
            intermediate_size: int = 4864,
            max_position_embeddings: int = 4096,
            num_attention_heads: int = 28,
            num_key_value_heads: int = 7,
            num_hidden_layers: int = 28,
            vocab_size: int = 8192,
            rms_norm_eps: float = 1e-05,
            rope_theta: float = 10000.0,
            flash_attn: bool = True,
            use_cache: bool = True,
            **kwargs
    ):
        super().__init__(**kwargs)
        self.dropout = dropout
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id
        self.unk_token_id = unk_token_id
        self.hidden_act = hidden_act
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.num_hidden_layers = num_hidden_layers
        self.vocab_size = vocab_size
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.flash_attn = flash_attn
        self.use_cache = use_cache
