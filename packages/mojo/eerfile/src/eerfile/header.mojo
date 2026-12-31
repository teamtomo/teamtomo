"""The acquisition metadata of an EER file."""


struct EERHeader(Copyable, Movable):
    """The acquisition metadata of an EER file, as its camera wrote it.

    `metadata` has every item of the file's XML as text, by name
    (`header.metadata["cameraName"]`); the units it gives are in `units`. The
    methods read the common ones, and are None where the file doesn't have them.
    """

    var metadata: Dict[String, String]
    var units: Dict[String, String]

    def __init__(out self, xml: List[String]) raises:
        """Parse `<metadata><item name="..." unit="...">...</item></metadata>`.
        """
        self.metadata = {}
        self.units = {}
        for text in xml:
            var pieces = text.split("<item")
            for i in range(1, len(pieces)):
                var piece = String(pieces[i])
                var close = piece.find(">")
                if not close:
                    continue
                var attributes = String(piece[byte = : close.value()])
                var end = piece.find("</item>", close.value())
                var name = _attribute(attributes, "name")
                if not end or not name:
                    continue
                self.metadata[name.value()] = _unescape(
                    String(piece[byte = close.value() + 1 : end.value()])
                )
                var unit = _attribute(attributes, "unit")
                if unit:
                    self.units[name.value()] = unit.value()

    def number(self, name: String) -> Optional[Float64]:
        """An item as a number: None if there is none, or it isn't one."""
        var text = self.metadata.get(name)
        if not text:
            return None
        try:
            return atof(text.value())
        except:
            return None

    def exposure_time(self) -> Optional[Float64]:
        """Seconds."""
        return self.number("exposureTime")

    def total_dose_per_pixel(self) -> Optional[Float64]:
        """Electrons per sensor pixel, over the movie."""
        return self.number("totalDose")

    def dose_rate_per_pixel(self) -> Optional[Float64]:
        """Electrons per sensor pixel per second."""
        return self.number("meanDoseRate")

    def pixel_height(self) -> Optional[Float64]:
        """Å, on the specimen."""
        return self._angstroms("sensorPixelSize.height")

    def pixel_width(self) -> Optional[Float64]:
        """Å, on the specimen."""
        return self._angstroms("sensorPixelSize.width")

    def total_dose(self) -> Optional[Float64]:
        """Electrons per square Å, over the movie."""
        var dose = self.total_dose_per_pixel()
        var height = self.pixel_height()
        var width = self.pixel_width()
        if not dose or not height or not width:
            return None
        return dose.value() / (height.value() * width.value())

    def _angstroms(self, name: String) -> Optional[Float64]:
        var meters = self.number(name)
        if not meters or meters.value() <= 0:
            return None
        return meters.value() * 1e10


def _attribute(attributes: String, name: String) -> Optional[String]:
    """The value of `name="value"`, or `name='value'`."""
    for quote in ['"', "'"]:
        var found = attributes.find(String(" ", name, "=", quote))
        if not found:
            continue
        var start = found.value() + name.byte_length() + 3
        var end = attributes.find(quote, start)
        if end:
            return _unescape(String(attributes[byte = start : end.value()]))
    return None


def _unescape(text: String) -> String:
    if "&" not in text:
        return text
    return (
        text.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", '"')
        .replace("&apos;", "'")
        .replace("&amp;", "&")
    )
