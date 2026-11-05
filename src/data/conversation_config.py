class ConversationConfig:
    def __init__(self, 
        overleap_probability:float=0.25, 
        overleap_percnet_start:float=0.05,
        overleap_percent_end:float=0.3,
        overleap_gammavariate_alpha:float=2.0,
        overleap_gammavariate_beta:float=0.18,
        speaker_duration_mu:float=1.0,
        speaker_duration_sigma:float=0.85
    ):
        assert self._check_probability_diaposon(overleap_probability)

        assert self._check_probability_diaposon(overleap_percnet_start)
        assert self._check_probability_diaposon(overleap_percent_end)
        assert overleap_percent_end >= overleap_percnet_start

        assert overleap_gammavariate_alpha > 0.0
        assert overleap_gammavariate_beta > 0.0

        self._overleap_probability = overleap_probability

        self._overleap_percnet_start = overleap_percnet_start
        self._overleap_percent_end = overleap_percent_end

        self._overleap_gammavariate_alpha = overleap_gammavariate_alpha
        self._overleap_gammavariate_beta = overleap_gammavariate_beta

        self._speaker_duration_mu = speaker_duration_mu
        self._speaker_duration_sigma = speaker_duration_sigma 

    def _check_probability_diaposon(self, probabulity_value:float) -> bool:
        return probabulity_value >= 0.0 and probabulity_value <= 1.0

    @property
    def overleap_probability(self):
        return self._overleap_probability

    @property
    def overleap_percnet_start(self):
        return self._overleap_percnet_start

    @property
    def overleap_percent_end(self):
        return self._overleap_percent_end

    @property
    def overleap_gammavariate_alpha(self):
        return self._overleap_gammavariate_alpha

    @property
    def overleap_gammavariate_beta(self):
        return self._overleap_gammavariate_beta

    @property
    def speaker_duration_mu(self):
        return self._speaker_duration_mu

    @property
    def speaker_duration_sigma(self):
        return self._speaker_duration_sigma