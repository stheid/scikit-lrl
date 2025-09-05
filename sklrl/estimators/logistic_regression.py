import jax
import jax.numpy as jnp
import optax
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted

class LogisticRegressionList(BaseEstimator, ClassifierMixin):
    def __init__(
            self,
            max_iter: int = 1000,
            tol: float = 1e-6,
            l2: float = 1e-5
    ):
        self.max_iter = max_iter
        self.tol = tol
        self.l2 = l2
        self.le = None

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self.le = LabelEncoder().fit(y)
        y = self.le.transform(y)

        self.classes_ = jnp.unique(y)
        self.n_classes_ = len(self.classes_)
        self.n_features_ = X.shape[1]

        # Initialize parameters
        self.params_ = {
            "weights": jnp.zeros((self.n_features_, self.n_classes_)),
            "bias": jnp.zeros(self.n_classes_),
        }

        # Loss function
        def loss_fn(params):
            return (optax.softmax_cross_entropy_with_integer_labels(
                        jnp.dot(X, params["weights"]) + params["bias"], y
                    ).mean()
                    + self.l2 * jnp.mean(params["weights"] ** 2))

        # Optimizer
        optimizer = optax.lbfgs()
        opt_state = optimizer.init(self.params_)
        value_and_grad = optax.value_and_grad_from_state(loss_fn)

        # Training loop
        @jax.jit
        def step(params, opt_state):
            value, grad = value_and_grad(params, state=opt_state)
            updates, opt_state = optimizer.update(
                grad, opt_state, params, value=value, grad=grad, value_fn=loss_fn
            )
            params = optax.apply_updates(params, updates)
            return params, opt_state, value, grad

        prev_loss = float("inf")
        for _ in range(self.max_iter):
            self.params_, opt_state, current_loss, grad = step(
                self.params_, opt_state
            )
            if abs(prev_loss - current_loss) < self.tol:
                break
            prev_loss = current_loss

        return self

    def predict(self, X):
        check_is_fitted(self)
        X = check_array(X)
        logits = jnp.dot(X, self.params_["weights"]) + self.params_["bias"]
        return self.le.inverse_transform(jnp.argmax(logits, axis=1))

    def predict_proba(self, X):
        check_is_fitted(self)
        X = check_array(X)
        logits = jnp.dot(X, self.params_["weights"]) + self.params_["bias"]
        return jax.nn.softmax(logits)


if __name__ == '__main__':
    from sklearn.datasets import fetch_openml
    from sklearn.linear_model import LogisticRegression

    data = fetch_openml(data_id=46764)
    X, y = data.data.values, data.target.values

    print(cross_val_score(LogisticRegressionList(max_iter=10000,l2=1e-4), X, y).mean())
    print(cross_val_score(LogisticRegression(max_iter=100000), X, y).mean())