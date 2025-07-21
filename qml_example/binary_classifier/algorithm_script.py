import logging
from braket.aws import AwsDevice
from braket.jobs.metrics import log_metric
from scipy.optimize import minimize
from binary_classifier import config, qnn

logging.basicConfig(format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
logger.setLevel(config.logLevel)


def train_circuit(device: AwsDevice, hyperparams: dict, training_data):
    """Train the QNN"""

    n_bits = len(training_data[0])
    logger.info(f"Bitstring size {n_bits}")
    n_iterations = int(hyperparams["n_iterations"])
    n_shots = int(hyperparams["n_shots"])
    task_batching = hyperparams["task_batching"] == "True"

    init_params = [1.0] * (2 * n_bits + 1)
    logger.info(f"Inital parameters are: {init_params}")

    binary_classifier_qnn = qnn.QNN(device, n_shots)

    def objective_function(x):
        if task_batching:
            # submit tasks in batch for all bitstrings in training data set
            log_loss_result = qnn.log_loss(
                training_data,
                binary_classifier_qnn.evaluate_batch([binary_classifier_qnn.create_circuit(bitstring, x) for bitstring in training_data])
            )
        else:
            # submit tasks individually for each bitstring in training data set
            log_loss_result = qnn.log_loss(
                training_data,
                [binary_classifier_qnn.evaluate(binary_classifier_qnn.create_circuit(bitstring, x)) for bitstring in training_data]
            )
        return log_loss_result

    def callback(intermediate_result):
        log_metric(
            metric_name="loss",
            value=intermediate_result.fun,
        )

    res = minimize(
        fun=objective_function,
        x0=init_params,
        method='BFGS',
        options={
            'disp': True,
            'maxiter': n_iterations
        },
        callback=callback
    )

    return res.x
