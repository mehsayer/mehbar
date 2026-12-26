import http.client
import io
import json
import urllib.error
import urllib.parse
import urllib.request
from types import SimpleNamespace

import pytest

from mehbar._widgets._weather import (
    Condition,
    MetNorway,
    OpenMeteo,
    OpenWeatherMap,
    Provider,
    Units,
    Weather,
    WeatherCache,
    apparent_temperature,
    compass,
    geocode,
)

METRIC, IMPERIAL = Units(False), Units(True)


def test_open_meteo():
    data = {
        "current": {
            "temperature_2m": 12.5,
            "apparent_temperature": 9.4,
            "relative_humidity_2m": 62,
            "is_day": 0,
            "weather_code": 61,
            "wind_speed_10m": 13.2,
            "wind_direction_10m": 244,
        }
    }
    weather = OpenMeteo(METRIC).parse(data)

    assert weather.condition == Condition.RAIN
    assert not weather.is_day
    assert (weather.temp, weather.feels_like, weather.humidity) == (12.5, 9.4, 62)
    assert (weather.wind_speed, weather.wind_direction) == (13.2, 244)


def test_met_norway_converts_units():
    data = {
        "properties": {
            "timeseries": [
                {
                    "data": {
                        "instant": {
                            "details": {
                                "air_temperature": 10.0,
                                "relative_humidity": 50.0,
                                "wind_speed": 10.0,
                                "wind_from_direction": 180.0,
                            }
                        },
                        "next_1_hours": {
                            "summary": {"symbol_code": "partlycloudy_night"}
                        },
                    }
                }
            ]
        }
    }

    metric = MetNorway(METRIC).parse(data)
    imperial = MetNorway(IMPERIAL).parse(data)

    assert metric.condition == Condition.PARTLY_CLOUDY
    assert not metric.is_day
    assert metric.wind_speed == pytest.approx(36)
    assert imperial.temp == pytest.approx(50)
    assert imperial.wind_speed == pytest.approx(22.37, abs=0.01)
    # computed, MET Norway does not report it
    assert metric.feels_like == pytest.approx(apparent_temperature(10, 50, 10))


@pytest.mark.parametrize(
    ("symbol", "condition"),
    [
        ("clearsky_day", Condition.CLEAR),
        ("fair_night", Condition.PARTLY_CLOUDY),
        ("cloudy", Condition.CLOUDY),
        ("fog", Condition.FOG),
        ("lightrainshowers_day", Condition.DRIZZLE),
        ("heavyrain", Condition.RAIN),
        ("sleetshowers_day", Condition.SNOW),
        ("rainandthunder", Condition.THUNDERSTORM),
    ],
)
def test_met_norway_symbols(symbol, condition):
    assert MetNorway.condition(symbol) == condition


def test_openweathermap_converts_metric_wind():
    data = {
        "main": {"temp": 20.0, "feels_like": 19.0, "humidity": 40},
        "wind": {"speed": 5.0, "deg": 90},
        "weather": [{"id": 802, "icon": "03d"}],
    }

    weather = OpenWeatherMap(METRIC, "key").parse(data)

    assert weather.condition == Condition.PARTLY_CLOUDY
    assert weather.is_day
    assert weather.wind_speed == pytest.approx(18)
    # mph in imperial units already
    assert OpenWeatherMap(IMPERIAL, "key").parse(data).wind_speed == 5.0


@pytest.mark.parametrize(
    ("code", "condition"),
    [
        (211, Condition.THUNDERSTORM),
        (301, Condition.DRIZZLE),
        (502, Condition.RAIN),
        (601, Condition.SNOW),
        (741, Condition.FOG),
        (800, Condition.CLEAR),
        (804, Condition.CLOUDY),
    ],
)
def test_openweathermap_codes(code, condition):
    assert OpenWeatherMap.condition(code) == condition


@pytest.mark.parametrize(
    ("degrees", "point"), [(None, None), (0, "N"), (44, "NE"), (180, "S"), (350, "N")]
)
def test_compass(degrees, point):
    assert compass(degrees) == point


@pytest.mark.display
def test_weather_widget_options(make_res_mgr):
    from mehbar._widgets.weather import WidgetWeather
    from mehbar.exceptions import BarConfigError

    def _make(options):
        res_mgr = make_res_mgr(f'[end.w]\ntype = "weather"\ninterval = 900\n{options}')
        return WidgetWeather("w", res_mgr)

    widget = _make("latitude = 52.5\nlongitude = 13.4\nramp = ['d0', 'd1']")
    # night conditions use the day entries without night ones
    assert widget.ramp_index(len(Condition) + 1) == 1

    with pytest.raises(BarConfigError, match="api_key"):
        _make('location = "Berlin"\nprovider = "openweathermap"')
    with pytest.raises(BarConfigError, match="location"):
        _make("")
    with pytest.raises(BarConfigError, match="unknown fields: 'pressure'"):
        _make('location = "Berlin"\nlabel = "{pressure}"')


@pytest.mark.display
def test_weather_requests_are_cached(make_res_mgr, tmp_path, monkeypatch):
    import anyio

    from mehbar._widgets import weather as weather_module

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    requests = []

    def _fetch(self, lat, lon):
        requests.append((lat, lon))
        return Weather(Condition.CLEAR, True, 20.0)

    monkeypatch.setattr(OpenMeteo, "fetch", _fetch)
    clock = [1000.0]
    monkeypatch.setattr(weather_module.time, "time", lambda: clock[0])

    def _widget():
        res_mgr = make_res_mgr(
            '[end.w]\ntype = "weather"\ninterval = 60\nlatitude = 47.27\nlongitude = 11.39'
        )
        return weather_module.WidgetWeather("w", res_mgr)

    widget = _widget()
    anyio.run(widget._update)
    clock[0] += 60
    anyio.run(widget._update)
    assert len(requests) == 1

    clock[0] += 15 * 60
    anyio.run(widget._update)
    assert len(requests) == 2

    # an update that comes a bit early by the wall clock is not skipped
    clock[0] += 15 * 60 - 0.01
    anyio.run(widget._update)
    assert len(requests) == 3

    # the clock was set back: the weather is stale
    clock[0] -= 3600
    anyio.run(widget._update)
    assert len(requests) == 4

    # a restarted bar uses the cached weather
    restarted = _widget()
    cached = restarted.cache.load()
    assert cached is not None and cached[1].temp == 20.0


@pytest.mark.display
@pytest.mark.parametrize(
    "error",
    [
        http.client.IncompleteRead(b"{", 100),
        http.client.BadStatusLine("nonsense"),
        # a reply of another shape
        AttributeError("'list' object has no attribute 'get'"),
    ],
)
def test_broken_reply_keeps_the_weather(
    make_res_mgr, tmp_path, monkeypatch, caplog, error
):
    import anyio

    from mehbar._widgets.weather import WidgetWeather

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    def _fetch(self, lat, lon):
        raise error

    monkeypatch.setattr(OpenMeteo, "fetch", _fetch)
    res_mgr = make_res_mgr(
        '[end.w]\ntype = "weather"\ninterval = 60\nlatitude = 47.27\nlongitude = 11.39'
    )

    anyio.run(WidgetWeather("w", res_mgr)._update)
    assert "cannot get the weather" in caplog.text


@pytest.fixture
def failing_widget(make_res_mgr, tmp_path, monkeypatch):
    """Returns a function making a widget whose requests fail with `errors`,
    one after another, and a list of its requests."""
    from mehbar._widgets.weather import WidgetWeather

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(WidgetWeather, "RETRY_DELAY", 0)

    def _make(*errors):
        errors, requests = list(errors), []

        def _fetch(self, lat, lon):
            requests.append((lat, lon))
            if errors:
                raise errors.pop(0)
            return Weather(Condition.CLEAR, True, 20.0)

        monkeypatch.setattr(OpenMeteo, "fetch", _fetch)
        # without an interval, it is updated once
        res_mgr = make_res_mgr(
            '[end.w]\ntype = "weather"\nlatitude = 47.27\nlongitude = 11.39'
        )
        return WidgetWeather("w", res_mgr), requests

    return _make


@pytest.mark.display
def test_unreachable_provider_is_tried_again(failing_widget, caplog):
    import anyio

    # e.g. the bar starts before the network is up
    offline = urllib.error.URLError("name resolution failed")
    widget, requests = failing_widget(offline, offline, TimeoutError())
    anyio.run(widget.run)

    assert len(requests) == 4
    assert widget._weather is not None and widget._available
    assert caplog.text.count("cannot get the weather") == 1


@pytest.mark.display
@pytest.mark.parametrize(
    "error",
    [
        urllib.error.HTTPError("", 429, "Too Many Requests", None, None),
        http.client.IncompleteRead(b"{", 100),
        KeyError("current"),
    ],
)
def test_failing_provider_is_not_asked_at_once(failing_widget, error):
    import anyio

    widget, requests = failing_widget(error)
    anyio.run(widget.run)
    assert len(requests) == 1

    anyio.run(widget._update)
    assert len(requests) == 1


# Requests


class _Response(io.BytesIO):
    pass


@pytest.fixture
def web(monkeypatch):
    """Replies to requests: `web.replies` are values or errors, one after
    another, `web.requests` are the addresses and parameters."""
    web = SimpleNamespace(replies=[], requests=[])

    def _urlopen(request, timeout):
        assert timeout and request.get_header("User-agent")
        url, _, query = request.full_url.partition("?")
        web.requests.append((url, dict(urllib.parse.parse_qsl(query))))
        reply = web.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return _Response(json.dumps(reply).encode())

    monkeypatch.setattr(urllib.request, "urlopen", _urlopen)
    return web


OPEN_METEO_REPLY = {"current": {"weather_code": 0, "temperature_2m": 20.4}}


@pytest.mark.parametrize(
    ("units", "temperature", "speed"),
    [(METRIC, "celsius", "kmh"), (IMPERIAL, "fahrenheit", "mph")],
)
def test_open_meteo_request(web, units, temperature, speed):
    web.replies.append(OPEN_METEO_REPLY)
    weather = OpenMeteo(units).fetch(1.5, -2.5)

    # the rest is optional
    assert weather == Weather(Condition.CLEAR, True, 20.4)
    ((url, params),) = web.requests
    assert url == OpenMeteo.URL
    assert (params["latitude"], params["longitude"]) == ("1.5", "-2.5")
    assert params["temperature_unit"] == temperature
    assert params["wind_speed_unit"] == speed


def test_met_norway_request(web):
    details = {"air_temperature": 5}
    data = {"instant": {"details": details}}
    web.replies.append({"properties": {"timeseries": [{"data": data}]}})
    weather = MetNorway(METRIC).fetch(1.23456789, 2)

    assert weather == Weather(Condition.CLOUDY, True, 5)
    # as it asks for
    assert web.requests == [(MetNorway.URL, {"lat": "1.2346", "lon": "2"})]


@pytest.mark.parametrize(
    ("units", "name"), [(METRIC, "metric"), (IMPERIAL, "imperial")]
)
def test_openweathermap_request(web, units, name):
    web.replies.append({"main": {"temp": 5}, "weather": [{"id": 800}]})
    weather = OpenWeatherMap(units, "key").fetch(1, 2)
    assert weather == Weather(Condition.CLEAR, True, 5)
    ((_, params),) = web.requests
    assert params == {"lat": "1", "lon": "2", "appid": "key", "units": name}


def test_geocoding(web):
    place = {"latitude": 1.5, "longitude": 2.5, "name": "Town", "country_code": "XY"}
    web.replies.extend([{"results": [place]}, {}])
    assert geocode("town") == (1.5, 2.5, "Town, XY")
    assert web.requests[0][1] == {"name": "town", "count": "1"}

    with pytest.raises(LookupError, match="'nowhere' not found"):
        geocode("nowhere")


def test_providers_are_abstract():
    provider = Provider(METRIC)
    with pytest.raises(NotImplementedError):
        provider.fetch(1, 2)
    with pytest.raises(NotImplementedError):
        provider.parse({})


def test_condition_texts():
    assert all(condition.text for condition in Condition)


# The cache


WEATHER = Weather(Condition.RAIN, False, 5.5, humidity=80)


def test_cache(tmp_path):
    cache = WeatherCache(tmp_path / "new", "a")
    assert cache.load() is None
    cache.save(5.0, WEATHER, "Town", (1, 2))
    assert cache.load() == (5.0, WEATHER, "Town", (1, 2))
    # of another location
    assert WeatherCache(tmp_path / "new", "b").load() is None

    for broken in ("{", "[]", "{}", '{"coords": [1, 2], "weather": {"condition": 99}}'):
        cache.path.write_text(broken)
        assert cache.load() is None


def test_cache_that_cannot_be_written(tmp_path, caplog):
    caplog.set_level("DEBUG")
    (tmp_path / "file").touch()
    WeatherCache(tmp_path / "file", "a").save(5.0, WEATHER, "Town", None)
    assert "cannot save the weather" in caplog.text


# The widget


@pytest.fixture
def make_weather(new_widget, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    def _make(options):
        return new_widget("weather", f'label = "{{temp}} {{location}}"\n{options}')

    return _make


@pytest.mark.display
def test_weather_of_a_place(make_weather, web):
    import anyio

    place = {"latitude": 1.5, "longitude": 2.5, "name": "Town"}
    web.replies.extend([{"results": [place]}, OPEN_METEO_REPLY])
    widget = make_weather('location = "town"')
    # until the weather is known
    assert not widget._available

    anyio.run(widget.run)
    assert widget._available and len(web.requests) == 2
    fields = widget._fields
    assert (fields["temp"], fields["location"]) == (20, "Town")
    assert (fields["condition"], fields["temp_unit"]) == ("Clear", "°C")
    assert fields["humidity"] is None and fields["wind_direction"] is None

    # restarted: neither the place nor the weather is requested again
    restarted = make_weather('location = "town"')
    anyio.run(restarted.run)
    assert restarted._fields == fields and len(web.requests) == 2


@pytest.mark.display
def test_night_weather(make_weather, monkeypatch):
    widget = make_weather("latitude = 1\nlongitude = 2")
    levels = []
    monkeypatch.setattr(
        widget, "set_new_content_i", lambda lvl, **_: levels.append(lvl)
    )
    widget._show(WEATHER)
    assert levels == [Condition.RAIN + len(Condition)]


@pytest.mark.display
def test_weather_ramp(make_weather):
    def _indexes(count):
        ramp = [str(idx) for idx in range(count)]
        widget = make_weather(f"latitude = 1\nlongitude = 2\nramp = {ramp}")
        night = len(Condition)
        return [widget.ramp_index(lvl) for lvl in (-1, 0, 1, night, night + 1)]

    day = len(Condition)
    assert _indexes(0) == [None] * 5
    assert _indexes(day) == [None, 0, 1, 0, 1]
    assert _indexes(2 * day) == [None, 0, 1, day, day + 1]


@pytest.mark.display
@pytest.mark.parametrize("code", [401, 403])
def test_rejected_key_disables_the_widget(make_weather, web, code):
    import anyio

    from mehbar.exceptions import BarConfigError

    web.replies.append(urllib.error.HTTPError("", code, "Unauthorized", None, None))
    widget = make_weather(
        'latitude = 1\nlongitude = 2\nprovider = "openweathermap"\napi_key = "key"'
    )
    with pytest.raises(BarConfigError, match="rejected the request") as info:
        anyio.run(widget.run)
    assert "key" not in str(info.value)


@pytest.mark.display
@pytest.mark.parametrize(
    ("options", "message"),
    [
        ('provider = "none"', "unknown provider 'none', not one of: 'open-meteo'"),
        ('units = "kelvin"', "'units' must be 'metric' or 'imperial'"),
        ("location = 5", "'location' must be a place name"),
        ("latitude = 91\nlongitude = 2", "'latitude' must be a number in -90..90"),
        ("latitude = 1\nlongitude = 181", "'longitude' must be a number in"),
        ('latitude = 1\nlongitude = "2"', "'longitude' must be a number"),
        ("latitude = 1", "'location', or 'latitude' and 'longitude', must be set"),
        ('provider = "openweathermap"\napi_key = 5', "needs an 'api_key'"),
    ],
)
def test_invalid_weather_options(make_weather, options, message):
    from mehbar.exceptions import BarConfigError

    with pytest.raises(BarConfigError, match=message):
        make_weather(options)
