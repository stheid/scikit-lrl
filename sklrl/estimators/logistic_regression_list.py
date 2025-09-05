import jax
import jax.numpy as jnp
import numpy as np
import optax
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_validate, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from sklearn.metrics import log_loss
from tqdm import trange



class LogisticRegressionList(BaseEstimator, ClassifierMixin):
    def __init__(
            self,
            max_iter: int = 5000,
            tol: float = 1e-6,
            l2: float = 1e-5
    ):
        self.max_iter = max_iter
        self.tol = tol
        self.l2 = l2
        self.le = None
        self.params_ = None

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self.le = LabelEncoder().fit(y)
        y = self.le.transform(y)

        clf = RandomForestClassifier().fit(X, y)
        self.f_ordering = np.argsort(-clf.feature_importances_)  # descending order

        # prepare data to allow for monotonic slices
        X_ = X.copy()
        X = X_[:, self.f_ordering]  # reorder features based on importance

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
            all_params = jnp.vstack((params["bias"], params["weights"]))
            return  sum(
                [
                    optax.softmax_cross_entropy_with_integer_labels(
                        jnp.dot(X[:, :stage], params["weights"][:stage]) + params["bias"], y
                    ).mean()
                    for stage in range(self.n_features_ + 1)
                ]
            ) + self.l2 * sum([jnp.mean(all_params[:stage+1] ** 2) for stage in range(self.n_features_ + 1)])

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
        for epoch in trange(self.max_iter):
            self.params_, opt_state, current_loss, grad = step(
                self.params_, opt_state
            )
            if abs(prev_loss - current_loss) < self.tol:
                break
            prev_loss = current_loss

        return self

    def predict(self, X):
        check_is_fitted(self)

        k = self.stage
        if k is None or k == -1:
            k = len(self)

        X = check_array(X)[:, self.f_ordering][:k]  # reorder features based on importance

        logits = jnp.dot(X, self.params_["weights"][:k]) + self.params_["bias"]
        return self.le.inverse_transform(jnp.argmax(logits, axis=1))

    def predict_proba(self, X):
        k = self.stage
        if k is None or k == -1:
            k = len(self)

        X = check_array(X)[:, self.f_ordering][:k]  # reorder features based on importance

        logits = jnp.dot(X, self.params_["weights"][:k]) + self.params_["bias"]
        return jax.nn.softmax(logits)

    def __iter__(self):
        self.stage = 0
        while self.stage != len(self) + 1:
            yield self
            self.stage = self.stage + 1
        self.stage = None

    def __getitem__(self, item):
        self.stage = item
        return self

    def __len__(self):
        return len(self.n_features_)


if __name__ == '__main__':
    from sklearn.datasets import fetch_openml
    from sklearn.linear_model import LogisticRegression

    data = fetch_openml(data_id=46764)
    X, y = data.data.values, data.target.values

    clf = LogisticRegressionList().fit(X, y)
    print(np.array([log_loss(y, clf_.predict_proba(X)) for clf_ in clf]).sum())

    print(cross_val_score(LogisticRegressionList(), X, y).mean())