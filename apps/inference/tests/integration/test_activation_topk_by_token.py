import pytest
from fastapi.testclient import TestClient

from neuronpedia_inference.schemas import (
    ActivationTopkByTokenRequest,
    ActivationTopkByTokenResponse,
)
from tests.conftest import (
    ABS_TOLERANCE,
    BOS_TOKEN_STR,
    INVALID_SAE_SOURCE,
    MODEL_ID,
    SAE_SELECTED_SOURCES,
    TEST_PROMPT,
    X_SECRET_KEY,
)

# Test specific constants
TOP_K = 3
ENDPOINT = "/v1/activation/topk-by-token"


def test_activation_topk_by_token_basic(client: TestClient):
    """
    Test basic functionality of the /activation/topk-by-token endpoint with a simple request.
    """
    # Test setup
    request = ActivationTopkByTokenRequest(
        prompt=TEST_PROMPT,
        model=MODEL_ID,
        source=SAE_SELECTED_SOURCES[0],
        top_k=TOP_K,
        ignore_bos=True,
    )

    # Expected response data
    expected_tokens = ["Hello", ",", " world", "!"]
    expected_features_by_token = {
        "Hello": [
            (16653, 42.62676239013672),
            (13715, 37.60386657714844),
            (20750, 16.366592407226562),
        ],
        ",": [
            (2494, 30.67664909362793),
            (1457, 15.97494888305664),
            (15348, 10.562987327575684),
        ],
        " world": [
            (22763, 23.09600257873535),
            (17362, 19.591167449951172),
            (2494, 13.326934814453125),
        ],
        "!": [
            (13413, 20.57109832763672),
            (2494, 12.832125663757324),
            (21841, 12.761429786682129),
        ],
    }

    # Make request
    response = client.post(
        ENDPOINT,
        json=request.model_dump(),
        headers={"X-SECRET-KEY": X_SECRET_KEY},
    )

    # Basic response validation
    assert response.status_code == 200
    data = response.json()
    response_model = ActivationTopkByTokenResponse(**data)

    # Validate tokens match expected
    assert response_model.tokens == expected_tokens, "Tokens don't match expected values"

    # Validate we have results for each token
    assert len(response_model.results) == len(expected_tokens), "Number of results doesn't match number of tokens"

    # Validate each token's top features
    for _, (token, result) in enumerate(zip(expected_tokens, response_model.results)):
        expected_features = expected_features_by_token[token]

        # Check we have the right number of features
        assert len(result.top_features) == TOP_K, f"Token '{token}' doesn't have {TOP_K} features"

        # Check each feature matches expected values
        for j, (expected_idx, expected_val) in enumerate(expected_features):
            actual_feature = result.top_features[j]
            # Features whose expected values are within the tolerance of each other may swap ranks.
            tied = [idx for idx, val in expected_features if abs(val - expected_val) <= ABS_TOLERANCE]
            assert actual_feature.feature_index in tied, (
                f"Token '{token}' feature {j}: expected index {expected_idx}, got {actual_feature.feature_index}"
            )
            assert pytest.approx(actual_feature.activation_value, abs=ABS_TOLERANCE) == expected_val, (
                f"Token '{token}' feature {j}: expected value {expected_val}, got {actual_feature.activation_value}"
            )


def test_activation_topk_by_token_with_bos(client: TestClient):
    """
    Test the endpoint with ignore_bos=False to verify BOS token handling.
    """
    # Test setup
    request = ActivationTopkByTokenRequest(
        prompt=TEST_PROMPT,
        model=MODEL_ID,
        source=SAE_SELECTED_SOURCES[0],
        top_k=TOP_K,
        ignore_bos=False,
    )

    # Expected response data (including BOS token)
    expected_tokens = [BOS_TOKEN_STR, "Hello", ",", " world", "!"]
    expected_features_by_token = {
        BOS_TOKEN_STR: [
            (8598, 581.174072265625),
            (12003, 476.55865478515625),
            (11433, 416.2978210449219),
        ],
        "Hello": [
            (16653, 42.62676239013672),
            (13715, 37.60386657714844),
            (20750, 16.366592407226562),
        ],
        ",": [
            (2494, 30.67664909362793),
            (1457, 15.97494888305664),
            (15348, 10.562987327575684),
        ],
        " world": [
            (22763, 23.09600257873535),
            (17362, 19.591167449951172),
            (2494, 13.326934814453125),
        ],
        "!": [
            (13413, 20.57109832763672),
            (2494, 12.832125663757324),
            (21841, 12.761429786682129),
        ],
    }

    # Make request
    response = client.post(
        ENDPOINT,
        json=request.model_dump(),
        headers={"X-SECRET-KEY": X_SECRET_KEY},
    )

    # Basic response validation
    assert response.status_code == 200
    data = response.json()
    response_model = ActivationTopkByTokenResponse(**data)

    # Verify BOS token is included at the start
    assert response_model.tokens[0] == BOS_TOKEN_STR, "BOS token not found at start"

    # Validate tokens match expected (including BOS)
    assert response_model.tokens == expected_tokens, "Tokens don't match expected values"

    # Validate we have results for each token
    assert len(response_model.results) == len(expected_tokens), "Number of results doesn't match number of tokens"

    # Validate each token's top features
    for _, (token, result) in enumerate(zip(expected_tokens, response_model.results)):
        expected_features = expected_features_by_token[token]

        # Check we have the right number of features
        assert len(result.top_features) == TOP_K, f"Token '{token}' doesn't have {TOP_K} features"

        # Check each feature matches expected values
        for j, (expected_idx, expected_val) in enumerate(expected_features):
            actual_feature = result.top_features[j]
            # Features whose expected values are within the tolerance of each other may swap ranks.
            tied = [idx for idx, val in expected_features if abs(val - expected_val) <= ABS_TOLERANCE]
            assert actual_feature.feature_index in tied, (
                f"Token '{token}' feature {j}: expected index {expected_idx}, got {actual_feature.feature_index}"
            )
            assert pytest.approx(actual_feature.activation_value, abs=ABS_TOLERANCE) == expected_val, (
                f"Token '{token}' feature {j}: expected value {expected_val}, got {actual_feature.activation_value}"
            )


def test_activation_topk_by_token_invalid_source(client: TestClient):
    """
    Test error handling for an invalid source.
    """
    request = ActivationTopkByTokenRequest(
        prompt=TEST_PROMPT,
        model=MODEL_ID,
        source=INVALID_SAE_SOURCE,
        top_k=TOP_K,
        ignore_bos=True,
    )

    response = client.post(
        ENDPOINT,
        json=request.model_dump(),
        headers={"X-SECRET-KEY": X_SECRET_KEY},
    )

    assert response.status_code == 400
    assert response.json()["error"] == f"Unknown source: {INVALID_SAE_SOURCE}"


def test_activation_topk_by_token_long_prompt(client: TestClient):
    """
    Test handling of a prompt that exceeds the token limit.
    """
    # Create a very long prompt that will exceed the token limit
    long_prompt = "This is a test prompt. " * 1000  # Repeat the prompt 1000 times

    request = ActivationTopkByTokenRequest(
        prompt=long_prompt,
        model=MODEL_ID,
        source=SAE_SELECTED_SOURCES[0],
        top_k=TOP_K,
        ignore_bos=True,
    )

    response = client.post(
        ENDPOINT,
        json=request.model_dump(),
        headers={"X-SECRET-KEY": X_SECRET_KEY},
    )

    assert response.status_code == 400
    data = response.json()

    expected_error_message = "Text too long: 6002 tokens, max is 500"
    assert data["error"] == expected_error_message
