def get_instruction(sample, language, gt_type, style):
    if language == "cn":
        if gt_type != "positive" or style != "instruction":
            raise AttributeError("Only positive samples and 'instruction' style are supported for Chinese instructions.")
        return sample["instruction_cn"]

    if gt_type == "negative":
        return sample[f"negative_{style}"]
    if style == "description" and style not in sample:
        # The released ScreenSpot-v2-variants annotations use this spelling.
        return sample["decription"]
    return sample[style]
