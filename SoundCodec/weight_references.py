"""Reference files used by the read-only local codec inventory.

Each entry specifies a cache root, subdirectory or Hub repository, and a
filename to SHA-256 mapping. Hub digests are Git LFS object IDs at the
linked revisions. DAC uses the default 8 kbps tags of descript-audio-codec
1.0.0. SQCodec uses the five trainable components in sq_codec 0.0.1.
"""

WEIGHTS = {
    # https://huggingface.co/Dongchao/AcademiCodec/blob/827e793904fe43cac45157efc26d0b6920cfda14/HiFi-Codec-16k-320d
    "academicodec_hifi_16k_320d": ("workdir", "", {
        "external_codecs/academicodec_hifi/HiFi-Codec-16k-320d":
            "6026d5327ef76bd31a01e64e00ccab355b37cc7b434938f018b9ec2b69bd62e4",
    }),
    # https://huggingface.co/Dongchao/AcademiCodec/blob/827e793904fe43cac45157efc26d0b6920cfda14/HiFi-Codec-16k-320d-large-universal
    "academicodec_hifi_16k_320d_large_uni": ("workdir", "", {
        "external_codecs/academicodec_hifi/HiFi-Codec-16k-320d-large-universal":
            "6496a7b7b8ab18bc5d5c866ca66a61c2ea15b8c21e6b5f9662a9a68622a8cbde",
    }),
    # https://huggingface.co/Dongchao/AcademiCodec/blob/827e793904fe43cac45157efc26d0b6920cfda14/HiFi-Codec-24k-320d
    "academicodec_hifi_24k_320d": ("workdir", "", {
        "external_codecs/academicodec_hifi/HiFi-Codec-24k-320d":
            "0b8fd01085946ecfa00a801a64a2e4c919c307265aceabe6a406b75cfbe77efa",
    }),
    # https://huggingface.co/AudioDecBenchmark/AudioDec/blob/d2379b0564ccce82f9ed10a27959c5a8fef905c3/autoencoder/symAD_libritts_24000_hop300/checkpoint-500000steps.pkl
    # https://huggingface.co/AudioDecBenchmark/AudioDec/blob/d2379b0564ccce82f9ed10a27959c5a8fef905c3/vocoder/AudioDec_v1_symAD_libritts_24000_hop300_clean/checkpoint-500000steps.pkl
    "audiodec_24k_320d": ("package_root", "", {
        "external_codecs/audiodec_autoencoder_24k_320d/checkpoint-500000steps.pkl":
            "563872c0c474205411cf637d3c512ba9c6d81f99526b29222a3bd81ae3be2a32",
        "external_codecs/audiodec_vocoder_24k_320d/checkpoint-500000steps.pkl":
            "0fa357fbad89213ab58c967598844f5f0ec77d6f0cfec31b285b252455eb5256",
    }),
    # https://huggingface.co/SWivid/AUV/blob/9654063ec30da3be68c7f32cc632e9a44667030e/auv.pt
    "auv": ("hub", "SWivid/AUV", {
        "auv.pt":
            "c46c160578771b97831102bb3f3df9efe0f8b160ba8227b5d1b808e9acab0e2c",
    }),
    # https://huggingface.co/Alethia/BigCodec/blob/c6548832eda95a09dcc3485d9b8ef097ce15f387/bigcodec.pt
    "bigcodec_1k": ("hub", "Alethia/BigCodec", {
        "bigcodec.pt":
            "1fba3806e87cc01c1a65bea22fa1becefbbf46881e4219593c4d9f3cf56206b9",
    }),
    # https://github.com/descriptinc/descript-audio-codec/releases/download/0.0.5/weights_16khz.pth
    "dac_16k": ("home", ".cache/descript/dac", {
        "weights_16khz_8kbps_0.0.5.pth":
            "95ab7176b67137d4d4c6c54b8d6ef3cea797faec228cb03ad084badcad570b4d",
    }),
    # https://github.com/descriptinc/descript-audio-codec/releases/download/0.0.4/weights_24khz.pth
    "dac_24k": ("home", ".cache/descript/dac", {
        "weights_24khz_8kbps_0.0.4.pth":
            "44bad592fc393e03eb0be7a5120b7d487fe9612fa41269dc03fca3d4b87e20ad",
    }),
    # https://github.com/descriptinc/descript-audio-codec/releases/download/0.0.1/weights.pth
    "dac_44k": ("home", ".cache/descript/dac", {
        "weights_44khz_8kbps_0.0.1.pth":
            "a88eed82a7024ccc1facdb1e605c4c2f99281c8118c22c9895ffa846d8fb61aa",
    }),
    # https://huggingface.co/alibaba-damo/audio_codec-freqcodec_magphase-en-libritts-16k-gr1nq32ds320-pytorch/blob/6620dd1fdbe379569a0c3b3a870f58ceab472a1d/model.pth
    "funcodec_en_libritts_16k_gr1nq32ds320": ("workdir", "", {
        "external_codecs/funcodec/funcodec_en_libritts-16k-gr1nq32ds320/model.pth":
            "bd1844f2446dbcb3a0497817f36a2fd453e18fc53883c1fbec35680962a19390",
    }),
    # https://huggingface.co/alibaba-damo/audio_codec-freqcodec_magphase-en-libritts-16k-gr8nq32ds320-pytorch/blob/4b3fc9494a14537edbc108388d2a4c3e3f272b5e/model.pth
    "funcodec_en_libritts_16k_gr8nq32ds320": ("workdir", "", {
        "external_codecs/funcodec/funcodec_en_libritts-16k-gr8nq32ds320/model.pth":
            "8aff94a8efc27157df3b1fa33a8e4da5cc3eaceb79f4e0c13a697c33e7cbdfd9",
    }),
    # https://huggingface.co/alibaba-damo/audio_codec-encodec-en-libritts-16k-nq32ds320-pytorch/blob/313f69d23b57459bc3d743ee987dadbb8681aca9/model.pth
    "funcodec_en_libritts_16k_nq32ds320": ("workdir", "", {
        "external_codecs/funcodec/funcodec_en_libritts-16k-nq32ds320/model.pth":
            "9cd0de900178ba5b7cc5f83977f445cc8e35d6ad84e5ed8a7f9ae744c842aeb3",
    }),
    # https://huggingface.co/alibaba-damo/audio_codec-encodec-en-libritts-16k-nq32ds640-pytorch/blob/02f860a594ca2ce763d0e305d38daae1a02d82ec/model.pth
    "funcodec_en_libritts_16k_nq32ds640": ("workdir", "", {
        "external_codecs/funcodec/funcodec_en_libritts-16k-nq32ds640/model.pth":
            "0dadcd96a021c229144d414471e2f334ebba4be391e298e3149b4c1cd77c95bf",
    }),
    # https://huggingface.co/alibaba-damo/audio_codec-encodec-zh_en-general-16k-nq32ds320-pytorch/blob/ef9fbae4943cb272b8803e8a0f3c974fa1003b1f/model.pth
    "funcodec_zh_en_16k_nq32ds320": ("workdir", "", {
        "external_codecs/funcodec/funcodec_zh_en_general_16k_nq32ds320/model.pth":
            "08dd881b74daa150c405418b613496e872bbad4edd2d3c1d6d94ecf7199ac42c",
    }),
    # https://huggingface.co/alibaba-damo/audio_codec-encodec-zh_en-general-16k-nq32ds640-pytorch/blob/4ee21ad7437127545d4954d228ef362124de99a1/model.pth
    "funcodec_zh_en_16k_nq32ds640": ("workdir", "", {
        "external_codecs/funcodec/funcodec_zh_en_general_16k_nq32ds640/model.pth":
            "11ae436b4a7b7fb089467fac539474787093581f889e433088f2487de4aae9f7",
    }),
    # https://huggingface.co/voidful/llm-codec/blob/a0ef01c0c2720fbadc2f8df7f30505c31d76d695/llm-codec.pt
    "llmcodec": ("hub", "voidful/llm-codec", {
        "llm-codec.pt":
            "76067770b0939d17b1560532edce18de75953db6db5eaf063803a1b713ea1f48",
    }),
    # https://huggingface.co/voidful/llm-codec-abl-ftp/blob/8d112f9a7ec834ae850adfc7fb4487dc515301e1/llm-codec.pt
    "llmcodec_abl_ftp": ("hub", "voidful/llm-codec-abl-ftp", {
        "llm-codec.pt":
            "280a36fc5d683d9258f10e9f7f4f12ff1dfbda8b7b4fd6fe9d1dd7dc99a36298",
    }),
    # https://huggingface.co/voidful/llmcodec-abl-k1/blob/8e3c2ae836382faeca177701c9da43e1f5dd56a9/llm-codec.pt
    "llmcodec_abl_k1": ("hub", "voidful/llmcodec-abl-k1", {
        "llm-codec.pt":
            "e840fcfcd9d3210960d916b0ae4db5f121d64dd7e1d6c6491ee4b117b64d96f0",
    }),
    # https://huggingface.co/voidful/llmcodec-abl-k10/blob/69dd8a1b6ca874f0acb7f8bf2e3aaceb7b2f8d30/llm-codec.pt
    "llmcodec_abl_k10": ("hub", "voidful/llmcodec-abl-k10", {
        "llm-codec.pt":
            "6bbf660898cf71157cb95c7f0e1d07f478cf6e05dc9bebe14fe4338e411a9787",
    }),
    # https://huggingface.co/voidful/llmcodec-abl-k3/blob/4a8597955237dffa02a9bdd138bd980f52a5cae3/llm-codec.pt
    "llmcodec_abl_k3": ("hub", "voidful/llmcodec-abl-k3", {
        "llm-codec.pt":
            "9dc2645988584707e481ed97ed78e58c2973fbbfe4a55e1eacfab72abd7e91d6",
    }),
    # https://huggingface.co/voidful/llm-codec-abl-sa/blob/ff868b5b676875dfd7b8d13b7721ab963527f1e8/llm-codec.pt
    "llmcodec_abl_sa": ("hub", "voidful/llm-codec-abl-sa", {
        "llm-codec.pt":
            "5efa7fb5893d3b8c56293278fb75e0b6b2a60b1f6e08f8e2a805fea0abdfd8ab",
    }),
    # https://github.com/xingchensong/S3Tokenizer/blob/68390f81b4186f013884d092701140c4f0f4083c/s3tokenizer/__init__.py
    "s3tokenizer_v1": ("xdg", "s3tokenizer", {
        "speech_tokenizer_v1.onnx":
            "23b5a723ed9143aebfd9ffda14ac4c21231f31c35ef837b6a13bb9e5488abb1e",
    }),
    "s3tokenizer_v1_25hz": ("xdg", "s3tokenizer", {
        "speech_tokenizer_v1_25hz.onnx":
            "56285ddd4a83e883ee0cb9f8d69c1089b53a94b1f78ff7e4a0224a27eb4cb486",
    }),
    "s3tokenizer_v2_25hz": ("xdg", "s3tokenizer", {
        "speech_tokenizer_v2_25hz.onnx":
            "d43342aa12163a80bf07bffb94c9de2e120a8df2f9917cd2f642e7f4219c6f71",
    }),
    "s3tokenizer_v3_25hz": ("xdg", "s3tokenizer", {
        "speech_tokenizer_v3_25hz.onnx":
            "23236a74175dbdda47afc66dbadd5bcb41303c467a57c261cb8539ad9db9208d",
    }),
    # https://huggingface.co/fnlp/SpeechTokenizer/blob/4d54939beef00572fa7bfe41ee35a335c3732f51/speechtokenizer_hubert_avg/SpeechTokenizer.pt
    "speech_tokenizer_16k": ("workdir", "", {
        "external_codecs/speechtokenizer_hubert_avg/SpeechTokenizer.pt":
            "d04593b6c9a4b475f91ca481141a6ef5b23e6ac112f347dd2b2717f193c1c728",
    }),
    # https://huggingface.co/twangodev/spine-codec/blob/3fb5c8d4e6d3411c19bb3c432d75563f7c45ea43/model.safetensors
    "spine": ("hub", "twangodev/spine-codec", {
        "model.safetensors":
            "66b6db52d6a13cf1f9b187938c195f86864971fabeefb0ab92737fdee7b8b060",
    }),
    # https://huggingface.co/zhai-lw/SQCodec/tree/e80e2630b238f283755e65e38b78f0fe809178ce/weights/0k75bps.v0
    "sqcodec_16k_0k75bps": ("home", ".cache/sq_codec/0k75bps.v0", {
        "decoder.pt":
            "ecf72e74f871656379675e50cd01bf1138d001592ab0f24dd538b719784077ab",
        "en_decoder.pt":
            "cc94ef19abb19d61ed30b73ef0d054fe70c47ee4e0e9c5ea5717db4032b163a4",
        "en_encoder.pt":
            "58722993c73b1cdeb36998e449149d87120afc994aa8e9ea567e4360d1609a6a",
        "encoder.pt":
            "f7608d2baf24ce4339ee7992baadf83b759d992e15708138ccb60d987d63610e",
        "quantizer.pt":
            "843fdf73882df5e17fad2a596735ce12d9ac22ce52ed8b6234ee922dd720b46a",
    }),
    # https://huggingface.co/zhai-lw/SQCodec/tree/e80e2630b238f283755e65e38b78f0fe809178ce/weights/12kbps.v0
    "sqcodec_16k_12kbps": ("home", ".cache/sq_codec/12kbps.v0", {
        "decoder.pt":
            "7643ace92b27fff6bfc67c40e584a4630cf70c5e5638cd09e633b82e3fb5c9fe",
        "en_decoder.pt":
            "74b3e827f99c569080778985d647bf87140bca9861e3eff04c83d343c3274324",
        "en_encoder.pt":
            "24a59403b571fd7effe80cf1f4956f5b5d1a4f84619aba5412048b1b1d63f14b",
        "encoder.pt":
            "b517270916ecd6eecc4097c2e549a999ba79daaead1ce2a46a61eb0fcd75f41e",
        "quantizer.pt":
            "a5c0491314afea40f10a66802bc8e6fbd70110b75142eb256444db744064eb17",
    }),
    # https://huggingface.co/zhai-lw/SQCodec/tree/e80e2630b238f283755e65e38b78f0fe809178ce/weights/1k5bps.v0
    "sqcodec_16k_1k5bps": ("home", ".cache/sq_codec/1k5bps.v0", {
        "decoder.pt":
            "4cdc140765cb62828586637cb5cf89c6c5f97f6cc9af2bbb092a2fad5248ae28",
        "en_decoder.pt":
            "a878c99911e6deceba888f04d13fd0867161608a61f799742caccb5337bf46ed",
        "en_encoder.pt":
            "00b3f347dd40ccb5ae1e1d73c8e1dbe2146ec7962480fd52c36e2be85ab44f75",
        "encoder.pt":
            "78c5230ad30052fee23a733a2127899403d1bb43f5e410346b0f806c549de4b5",
        "quantizer.pt":
            "8a78fa1977a6fe11d7c1ac8347a5fb316a78d17232b24e7553049d6b77c4da19",
    }),
    # https://huggingface.co/zhai-lw/SQCodec/tree/e80e2630b238f283755e65e38b78f0fe809178ce/weights/3kbps.v0
    "sqcodec_16k_3kbps": ("home", ".cache/sq_codec/3kbps.v0", {
        "decoder.pt":
            "7b8cf52135ec830de4e08f1ace97281782bd19a4d532aba0235be864143e86e1",
        "en_decoder.pt":
            "be1f730b4e0e18522187eea519a13f21594c9b691184583da4e6775ea341c4b9",
        "en_encoder.pt":
            "696dd61295d1d1705e585f279c2d515a8f752c9c5665009d2990ad753ead5d2d",
        "encoder.pt":
            "1ee15f2cef6811967cabd3bfa7f8c7315d67f5495341fe9a40136de7d4e4d404",
        "quantizer.pt":
            "d9b9cef09e41c825ec354c93b831339b7ee3341ca4a36c5a8caba1a331d52913",
    }),
    # https://huggingface.co/zhai-lw/SQCodec/tree/e80e2630b238f283755e65e38b78f0fe809178ce/weights/6kbps.v0
    "sqcodec_16k_6kbps": ("home", ".cache/sq_codec/6kbps.v0", {
        "decoder.pt":
            "ac88fa3bf697441ff7c98037c5f6425b70becf6e64e0eb339514593e30feaa63",
        "en_decoder.pt":
            "9fed228b1de59fc0ca6f12f0ebec3674437de8b9bf14dc58cf15a17731166952",
        "en_encoder.pt":
            "f257762202e8fe79a26b07daa636b1de47791e779de79d96cd97db8eafa709c0",
        "encoder.pt":
            "13ba35cd5178398691726e7a6b2fcc78cb208fd1533fd99be69fb6167f5722a3",
        "quantizer.pt":
            "f6eb5f32068228ee823c273739fbc9a36f17fdb75f26e65f4717a3a27f486c6e",
    }),
    # https://huggingface.co/zhai-lw/SQCodec/tree/e80e2630b238f283755e65e38b78f0fe809178ce/weights/12kbps_24khz.v0
    "sqcodec_24k_12kbps": ("home", ".cache/sq_codec/12kbps_24khz.v0", {
        "decoder.pt":
            "d0c6880e4aae30581ac9399d1f326b9047d8c105d94a50831d47ff9c44f081ec",
        "en_decoder.pt":
            "ce4ea00350e05b2092afd9c24a1d8ec92c1e97c787c59fef1dd2d3a69df9e0fa",
        "en_encoder.pt":
            "81a46027d79befe2ecbda108a3ca66ee28217f5a16241e4d4965059a27c98c27",
        "encoder.pt":
            "e341818f80449be9114d14dd18a8be4fb55c188abd36b523991292894ff98e3c",
        "quantizer.pt":
            "4464e5cbfc647f73603cddbbe386ac9c589f96c7f97a62ed161a8389f383f078",
    }),
    # https://huggingface.co/zhai-lw/SQCodec/tree/e80e2630b238f283755e65e38b78f0fe809178ce/weights/24kbps_24khz.v0
    "sqcodec_24k_24kbps": ("home", ".cache/sq_codec/24kbps_24khz.v0", {
        "decoder.pt":
            "d34ba3a0cfa5efbeb095927892040bcb2338c5b15dd7988a1aa000b987291ef2",
        "en_decoder.pt":
            "4c3531dd1ac105380fb9e28557c59fad0a78c275c4e72875bbdbf315ce691732",
        "en_encoder.pt":
            "85c181fdbdf9909d93ae3a4f2ba7b8e253505eb24ba393460a21f2ea4d29eb4f",
        "encoder.pt":
            "7c3fe0abb5e247e59911547455cb41c4245596132ffc2c92b84fec2470372f93",
        "quantizer.pt":
            "9d98726e6eaaf61e85e2fdcf8a24f24fe5592e627c32dc67ad5a3e32ec5ce703",
    }),
    # https://huggingface.co/Yidiii/UniCodec_ckpt/blob/4aa066c627c33728da013f2f7db3d1beecb0b34c/unicode.ckpt
    "unicodec_24k": ("workdir", "", {
        "unicodec_model/unicode.ckpt":
            "36c387bf6385b46420c1428eefbc3dedef24dfc5e7197b9d08e2e26260820096",
    }),
    # https://huggingface.co/novateur/WavTokenizer-large-unify-40token/blob/7dc47a9450ce71cab736434b7645604013ca028b/wavtokenizer_large_unify_600_24k.ckpt
    "wavtokenizer_24k_large_600_4096": ("workdir", "external_codecs/wavtokenizer_model", {
        "wavtokenizer_large_unify_600_24k.ckpt":
            "72182c1b6bd5ea7f84cf3ec78a0a3244cf42daa660b2e9bce23f5d74064d8205",
    }),
    # https://huggingface.co/novateur/WavTokenizer-large-speech-75token/blob/f0eafde4078a49b3875d79d33632a252dcd02f60/wavtokenizer_large_speech_320_v2.ckpt
    "wavtokenizer_24k_large_speech_75token": ("workdir", "external_codecs/wavtokenizer_model", {
        "wavtokenizer_large_speech_320_v2.ckpt":
            "5dd430d5f0d96e2313babb1b896d0f990b65bfd143b2894fc3851cfc3cca9846",
    }),
    # https://huggingface.co/novateur/WavTokenizer-medium-speech-75token/blob/8858552e69270816d6aeb37bfcf3b770769d4899/wavtokenizer_medium_speech_320_24k_v2.ckpt
    "wavtokenizer_24k_medium_600_4096": ("workdir", "external_codecs/wavtokenizer_model", {
        "wavtokenizer_medium_speech_320_24k_v2.ckpt":
            "633cc3b5b4b008318df15c995218a7820df52c74873bc8c9343be1d3a3184d78",
    }),
    # https://huggingface.co/novateur/WavTokenizer/blob/917d513b3162144a78642448d3bb0516d1f51ed2/WavTokenizer_small_600_24k_4096.ckpt
    "wavtokenizer_24k_small_600_4096": ("workdir", "external_codecs/wavtokenizer_model", {
        "WavTokenizer_small_600_24k_4096.ckpt":
            "d44c40fbb83d2d42329ac098e252a31b5708fb7b3bf864d108dd3ed26911d004",
    }),
}
