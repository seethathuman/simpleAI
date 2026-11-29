import json
from math import exp
from random import random


def _leaky_relu(value):
    return max(value * 0.1, value)

def _step(value):
    if value > 0:
        return 1
    return 0

def _sigmoid(value):
    return 1/(1+exp(-value))

def _sigmoid_d(value):
    # sigmoid derivative: sigmoid(value) * (1 - sigmoid(value))
    return _sigmoid(value) * (1 - _sigmoid(value))

def transform(value):
    return _sigmoid(value)

def transform_d(value):
    return _sigmoid_d(value)

class Node:
    def __init__(self, label=None, transformer=transform, transformer_d=transform_d):
        self.layer = None
        self.value = 0
        self.bias = random()
        self.label = label
        self.connections = []
        self.outconnections = []
        self.delta = 0
        self.weighted_input = 0
        self.transformer = transformer
        self.transformer_d = transformer_d

    def calculate(self):
        self.weighted_input = self.bias
        for connection in self.connections:
            self.weighted_input += connection.calculate()
        self.value = self.transformer(self.weighted_input)
        # print(f"Calculating node {self.label}, value={self.value}")
        return self.value

class Connection:
    def __init__(self, origin=None, end=None):
        self.weight = random()
        self.value = 0
        self._origin = None
        self.origin = origin
        self._end = None
        self.end = end

    @property
    def end(self):
        return self._end

    @end.setter
    def end(self, new_node: Node):
        # print(f'Setting connection end for {new_node.label}')
        if self._end and self in self._end.connections:
            self._end.connections.remove(self)
        self._end = new_node
        new_node.connections.append(self)

    @property
    def origin(self):
        return self._origin

    @origin.setter
    def origin(self, new_node: Node):
        # print(f'Setting connection origin for {new_node.label}')
        if self._origin and self in self._origin.outconnections:
            self._origin.outconnections.remove(self)
        self._origin = new_node
        new_node.outconnections.append(self)

    def calculate(self):
        self.value = self.origin.value * self.weight
        return self.value

class Network:
    def __init__(self, layers: int):
        if layers <= 1:
            raise Exception("Layers must be an integer greater than 1.")
        self._bias_cost_gradient = None
        self._weight_cost_gradient = None
        self.__bias_cost_gradient = None
        self.layers = []
        self.nodes = []
        self.connections = []
        self.__weight_cost_gradient = []
        for i in range(layers):
            self.layers.append([])

    def add(self, node: Node, layer: int) -> Node:
        node.layer = layer
        self.nodes.append(node)
        self.layers[layer].append(node)
        return node

    def get_node_by_label(self, label) -> Node| None:
        for node in self.nodes:
            if node.label == label:
                return node

    def get_node_by_layer(self, layer:int, node_id:int):
        return self.node(layer, node_id)

    def node(self, layer:int, nodeid:int):
        return self.layers[layer][nodeid]

    def get_count(self, layer=None):
        return self.count(layer)

    def count(self, layer=None):
        if layer is None:
            return len(self.layers)
        return len(self.layers[layer])

    def add_connections(self, origin:int, end:int):
        for origin_node in self.layers[origin]:
            for end_node in self.layers[end]:
                self.connections.append(Connection(origin_node, end_node))

    def calculate(self, inputs: list=None):
        if inputs:
            for i in range(len(self.layers[0])):
                self.layers[0][i].bias = inputs[i]
        for layer in self.layers:
            for node in layer:
                node.calculate()

    def get_end_connections_in_layer(self, layer:int):
        connections = []
        for node in self.layers[layer]:
            connections.extend(node.connections)
        return connections

    def save_values(self):
        weights = []
        for connection in self.connections:
            weights.append(connection.weight)
        biases = []
        for node in self.nodes:
            biases.append(node.bias)
        return [weights, biases]

    def restore_values(self, values: list):
        weights = values[0]
        for i in range(len(weights)):
            self.connections[i].weight = weights[i]

        biases = values[1]
        for i in range(len(biases)):
            self.nodes[i].bias = biases[i]
        return self

    def get_cost_for_datapoint(self, datapoint:dict):
        for label in datapoint["input"]:
            self.get_node_by_label(label).bias = datapoint["input"][label]
        self.calculate()
        cost = 0
        for label in datapoint["output"]:
            # cost derivative: 2 * (activation - expected)
            temp_cost = self.get_node_by_label(label).value - datapoint["output"][label]
            cost += temp_cost * temp_cost
        return cost

    def get_cost_for_data(self, data):
        if not isinstance(data, (dict, list)):
            with open(data) as f:
                data = json.load(f)
        cost = 0
        for datapoint in data:
            cost += self.get_cost_for_datapoint(data[datapoint])
        return cost / len(data)

    def learn(self, learn_rate:float, data: dict):
        self._bias_cost_gradient = []
        self._weight_cost_gradient = []
        for datapoint in data:
            self.update_gradients(data[datapoint])
            if self._weight_cost_gradient:
                for i in range(len(self._weight_cost_gradient)):
                    self._weight_cost_gradient[i] += self.__weight_cost_gradient[i]
            else:
                self._weight_cost_gradient = self.__weight_cost_gradient

            if self._bias_cost_gradient:
                for i in range(len(self._bias_cost_gradient)):
                    self._bias_cost_gradient[i] += self.__bias_cost_gradient[i]
            else:
                self._bias_cost_gradient = self.__bias_cost_gradient

        self.apply_gradients(learn_rate / len(data))
        return self.get_cost_for_data(data)

    def apply_gradients(self, learn_rate: float):
        for i in range(len(self.connections)):
            connection = self.connections[i]
            connection.weight -= self._weight_cost_gradient[i] * learn_rate

        for i in range(len(self.nodes)):
            node = self.nodes[i]
            node.bias -= self._bias_cost_gradient[i] * learn_rate

    def update_gradients(self, datapoint:dict):
        for label in datapoint["input"]:
            self.get_node_by_label(label).bias = datapoint["input"][label]
        self.calculate()
        self.__weight_cost_gradient = []
        self.__bias_cost_gradient = []

        self.calculate_output_layer_nodedeltas(datapoint["output"])
        self.update_weight_gradients(-1)

        for i in range(len(self.layers)-2, -1, -1):
            self.calculate_hidden_layer_nodedeltas(i)
            self.update_weight_gradients(i)

    def update_weight_gradients(self, layer:int):
        _weight_cost_gradient = []
        for connection in self.get_end_connections_in_layer(layer):
            _weight_cost_gradient.append(connection.origin.value * connection.end.delta)
        _weight_cost_gradient.extend(self.__weight_cost_gradient)
        self.__weight_cost_gradient = _weight_cost_gradient

        _bias_cost_gradient = []
        for node in self.layers[layer]:
            _bias_cost_gradient.append(node.delta)
        _bias_cost_gradient.extend(self.__bias_cost_gradient)
        self.__bias_cost_gradient = _bias_cost_gradient

    def calculate_output_layer_nodedeltas(self, datapoint:dict):
        nodedeltas = []
        for i in range(len(datapoint)):
            # cost derivative: 2 * (activation - expected)
            current_node = self.layers[-1][i]
            cost_derivative = 2 * (current_node.value - datapoint[current_node.label])
            activation_derivative = current_node.transformer_d(current_node.weighted_input)
            current_node.delta = activation_derivative * cost_derivative
            nodedeltas.append(current_node.delta)
        return nodedeltas

    def calculate_hidden_layer_nodedeltas(self, layer:int):
        nodedeltas = []
        # (olddeltas * weights) * act_d(value)
        for i in range(len(self.layers[layer])):
            node = self.layers[layer][i]
            new_nodedelta = 0
            for connection in node.outconnections:
                new_nodedelta += connection.end.delta * connection.weight
            new_nodedelta *= node.transformer_d(node.weighted_input)
            node.delta = new_nodedelta
            nodedeltas.append(new_nodedelta)
        return nodedeltas