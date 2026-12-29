"""Run the mixer example with linearly ramped contact chemical potentials."""

from pathlib import Path

from qimpy import io, rc
from qimpy.profiler import StopWatch
from qimpy.transport import Transport


def main() -> None:
    io.log_config()
    rc.init()

    yaml_path = Path(__file__).resolve().parent / "mixer.yaml"
    input_dict = io.dict.key_cleanup(io.yaml.load(str(yaml_path)))
    input_dict = io.dict.remove_units(input_dict)

    # Replace constant contact dmu with a linear ramp from 0 to dmu_final over t_max:
    t_max = input_dict["time_evolution"]["t_max"]
    for contact in input_dict["geometry"]["contacts"].values():
        if "dmu" in contact:
            dmu_final = contact["dmu"]
            contact["dmu"] = lambda t, dmu_final=dmu_final: dmu_final * (t / t_max)

    transport = Transport(**input_dict)
    transport.run()

    rc.free()
    rc.report_end()
    StopWatch.print_stats()


if __name__ == "__main__":
    main()
