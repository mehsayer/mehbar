import errno

from mehbar.widget import WidgetBase


class WidgetCPUFrequency(WidgetBase):
    """Shows the CPU frequency in GHz. The widget is hidden while it cannot be
    read."""

    TYPE = "cpu_fq"
    POLLING = True

    async def run(self):
        from psutil import cpu_freq

        seen = False

        while await self.sleep_interval():
            try:
                if (fq := cpu_freq()) is None:
                    raise OSError(errno.ENODEV, "CPU frequency is not available")
            except OSError:
                # not supported at all
                if not seen:
                    raise
                self.set_available_i(False)
                continue

            seen = True
            self.set_available_i(True)

            # 'max' may be zero if cannot be determined,
            # 'current' may be more than 'max'
            percentage = round((fq.current / max(fq.current, fq.max, 1)) * 100)

            self.set_new_content_i(
                percentage,
                percent=percentage,
                fq_min=round(fq.min / 1000, 2),
                fq_max=round(fq.max / 1000, 2),
                fq=round(fq.current / 1000, 2),
            )
