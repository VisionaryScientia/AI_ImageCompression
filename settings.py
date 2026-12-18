class settings():
    """
    Modify this settings for processing
    """
    batch_size = 128
    inpaint_size = 8
    input_size = 24
    # max processing size, if an input image has bigger dims it is resized for faster processing
    max_dim = 768
    # grayscale images only
    channels = 1
    # use low-variance block mask
    zero_diff = 0
    # loss can be 'huber', 'mae', 'binary_crossentropy', "mean_squared_error" or empty string for inference mode
    #  initialize with binary_crossentropy -> then 5 enochs mae -> finalization with huber
    loss = 'huber'
    learning_rate = 0.0005 # 0.001 -> 0.0006 -> 0.0002 -> 0.0001
    # adam soft normalizer, start value 1.e-7, fine tuning 1.e-8
    epsilon = 1.e-8
    quantize_latent = False # after validation loss value stabilization turn on quantization
    steps_per_epoch = 1600
    #bayesian_decay = float('inf') # 0.5    # float('inf')
    bayesian_decay = 1.