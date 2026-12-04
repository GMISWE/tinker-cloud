"""Two fields the SDK sends that this server cannot honour reach the client as errors naming them: a project other
than the server's one, and `record_stability_info=True`."""
import pytest
import tinker
from tinker import types

from .conftest import API_KEY


def test_a_service_client_for_another_project_fails_naming_it_and_the_variable(server):
    """Catches create_session dropping project_id: the SDK's session for project p1 opened in `default`, and a user
    carrying hosted Tinker's TINKER_PROJECT_ID got no word that this server has one project."""
    client = tinker.ServiceClient(project_id="p1", base_url=server.base_url, api_key=API_KEY)
    with pytest.raises(tinker.NotFoundError) as refused:
        client.create_lora_training_client(base_model="fake/tiny", rank=2)
    assert "p1" in str(refused.value) and "TINKER_PROJECT_ID" in str(refused.value), str(refused.value)


def test_a_sampler_that_records_stability_info_fails_its_sample_naming_the_field(service_client):
    """Catches record_stability_info=True dropped without a word: the client would get samples with no stability
    records, while the SDK's default (false) must still be served."""
    tc = service_client.create_lora_training_client(base_model="fake/tiny", rank=2).result()
    path = tc.save_weights_for_sampler("stability").result().path
    prompt, params = types.ModelInput.from_ints([1, 2]), types.SamplingParams(max_tokens=2)
    served = service_client.create_sampling_client(model_path=path).result()
    assert len(served.sample(prompt=prompt, num_samples=1, sampling_params=params).result().sequences) == 1
    recording = service_client.create_sampling_client(model_path=path, record_stability_info=True).result()
    with pytest.raises(tinker.BadRequestError) as refused:
        recording.sample(prompt=prompt, num_samples=1, sampling_params=params).result()
    assert "record_stability_info" in str(refused.value), str(refused.value)
