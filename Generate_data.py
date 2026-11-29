import json
from random import random

data = {}

for i in range(100):
    data[i] = {}
    i1 = random()
    i2 = random()
    data[i]["input"] = {}
    data[i]["output"] = {}
    data[i]["input"]["i1"] = i1
    data[i]["input"]["i2"] = i2
    if i1 > 0.7 or i2 > 0.5:
        data[i]["output"]["safe"] = 0
        data[i]["output"]["unsafe"] = 1
    else:
        data[i]["output"]["safe"] = 1
        data[i]["output"]["unsafe"] = 0

with open("berry.json", "w") as f:
    json.dump(data, f)