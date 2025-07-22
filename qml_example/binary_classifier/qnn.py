from braket.circuits import Circuit, Observable, FreeParameter
from binary_classifier import config
from typing import Union, List
import numpy as np
import logging
import sklearn.metrics as sklm
import time


logger = logging.getLogger(__name__)
logger.setLevel(config.logLevel)


class QNN:
    def __init__(self, device, n_shots):
        self.device = device
        self.n_shots = n_shots

    def create_circuit(self, bitstring: str, pars: List[Union[int, float]]):
        # size of the quantum neural net circuit
        n_qubits = len(bitstring) + 1  # extra qubit is allocated for the label

        circuit = Circuit()
        # add XX gate between qubit i and the label qubit,
        # single-qubit X and Y rotations,
        # and initialize the input state to the one specified by bitstring
        circuit.rx(n_qubits - 1, pars[0])
        for ind in range(n_qubits - 1):
            angles = pars[2*ind + 1:2*ind+1+2]
            if bitstring[ind] == '1':
                circuit.x(ind)
            circuit.ry(ind, angles[0]).xx(ind, n_qubits - 1, angles[1])

        # add Z observable to the label qubit
        observable = Observable.Z()
        circuit.expectation(observable, target=[n_qubits - 1])

        return circuit

    def evaluate(self, circuit: Circuit):
        timer_start = time.perf_counter()
        logger.debug(f"Submitting task...")
        task = self.device.run(circuit, shots=self.n_shots)
        logger.debug(f"Submitted task with id={task.id}")
        result = task.result().values[0]
        timer_stop = time.perf_counter()
        logger.debug(f"Received result for task with id={task.id} Duration={timer_stop - timer_start:0.4f}")
        return result

    def evaluate_batch(self, circuits: List[Circuit]):
        timer_start = time.perf_counter()
        logger.debug(f"Submitting batch of tasks...")
        batch = self.device.run_batch(circuits, shots=self.n_shots)
        logger.debug(f"Submitted batch of tasks {list(map(lambda task: task.id, batch.tasks))}")
        results = batch.results()
        timer_stop = time.perf_counter()
        logger.debug(f"Received results for batch of tasks {list(map(lambda task: task.id, batch.tasks))} Duration={timer_stop - timer_start:0.4f}")
        return list(map(lambda result: result.values[0], results))


def parity(bitstring: str):
    # Function that computes the label of a given feature bit sting bitStr
    count = 0
    for ind in range(len(bitstring)):
        if bitstring[ind] == '1':
            count += 1
    return count % 2


def log_loss(training_set: List[str], results: List[Union[int, float]]):
    res = 0.0
    for idx, bitstring in enumerate(training_set):
        if parity(bitstring) == 0:
            res += -np.log2(1.0 - 0.5 * (1.0 - results[idx]))
        else:
            res += -np.log2(0.5 * (1.0 - results[idx]))

    y_true = [parity(bitstring) for bitstring in training_set]
    y_pred = [0.5*(1.0 - result) for result in results]
    log_loss_result = sklm.log_loss(y_true, y_pred, normalize=False)
    # logger.debug(f"custom log loss:  {res}, sklearn log loss: {log_loss_result}")
    return log_loss_result


def cost(trainSet, pars, device):
    cost = 0.0
    for ind in range(np.size(trainSet)):
        ## run QNN on Braket device
        task = device.run(QNN(trainSet[ind],pars), shots=0)
        ## retrieve the run results <Z>
        result = task.result()

        if parity(trainSet[ind])==0:
            cost += -np.log2(1.0-0.5*(1.0-result.values[0]))
        else:
            cost += -np.log2(0.5*(1.0-result.values[0]))

    print ("Current value of the loss function: ", cost)
    return cost