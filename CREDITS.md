# Credits for the real photograph

## `data/real/car_park.jpg`

| field | value |
| --- | --- |
| Title | `Cars in a Car Park (8839560613).jpg` |
| Subject | An elevated fixed-camera view of a seafront car park, with the painted bay lines visible |
| Author | oatsy40 (Flickr) |
| Licence | CC BY 2.0 Generic — https://creativecommons.org/licenses/by/2.0/ |
| Source | https://commons.wikimedia.org/wiki/File:Cars_in_a_Car_Park_(8839560613).jpg (originally https://flickr.com/photos/68089229@N06/8839560613, licence confirmed by the Commons FlickreviewR bot on 3 December 2021) |
| Original size | 4608 x 2592 |
| Changes made | Downloaded the 1920 px Wikimedia thumbnail, resized to 1600 x 900, re-encoded as JPEG at quality 88. No crop, no rotation, no colour correction, no retouching. |

Attribution for a re-use of the figures in `docs/`: "oatsy40, CC BY 2.0, via Wikimedia Commons".

## `data/real/bays.json`

Not an image: the nine bay quads were traced by hand on the photograph above, and each carries a
hand label (`occupied`) that is the ground truth for the real-data numbers in the README. Those labels
are the author's own visual reading of the photograph.

## Figures derived from it

`docs/real_parking.jpg` is an output of this repository computed from the photograph and the bay table
(annotated still plus the per-bay score chart). It is a derived work and carries the same CC BY 2.0
attribution.

## Synthetic images

Every frame used by `demo` is rendered by `parking_counter.py` itself (`render_background`,
`draw_car`, `render_frame`). Nothing in the synthetic results comes from a photograph, and the README
labels those numbers as synthetic throughout.
