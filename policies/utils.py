def extract_reasoning_components(generated_text):
    # Remove prefix
    generated_text = generated_text.split("\nOut: ")[1]
    lines = generated_text.split("\n")
    results = {}
    for line in lines:
        line_label, line_text = line.split(": ")
        results[line_label] = line_text
    return results