"""Chart response adapter shared by workflow and evaluation."""
def chart_series(points):
    return {
        "timestamps": [point["timestamp"] for point in points],
        "values": [point["pm25"] for point in points],
        **({
            "lower": [point["lower"] for point in points],
            "upper": [point["upper"] for point in points],
        } if points and "lower" in points[0] else {}),
    }
