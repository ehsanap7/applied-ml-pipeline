import pytest
from explanations.strategy_design_pattern import (
    BitcoinPayment,
    CreditCardPayment,
    PaymentMethod,
    PayPalPayment,
    ShoppingCart,
)


@pytest.mark.parametrize(
    ("payment_method", "expected"),
    [
        (CreditCardPayment(), "Paying 100 using Credit Card."),
        (PayPalPayment(), "Paying 100 using PayPal."),
        (BitcoinPayment(), "Paying 100 using Bitcoin."),
    ],
)
def test_checkout_uses_given_strategy(payment_method: PaymentMethod, expected: str) -> None:
    assert ShoppingCart(payment_method).checkout(100) == expected


def test_strategy_can_be_swapped_at_runtime() -> None:
    cart = ShoppingCart(CreditCardPayment())
    cart.payment_method = PayPalPayment()
    assert cart.checkout(50) == "Paying 50 using PayPal."


def test_payment_method_interface_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError):
        PaymentMethod()
