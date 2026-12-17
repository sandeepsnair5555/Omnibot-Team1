import json
import os
import sys
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import urlopen


def create_data():
  """Creates the data."""
  data = {}
  data['API_key'] = os.environ.get('GOOGLE_MAPS_API_KEY', '')
  data['addresses'] = ['3610+Hacks+Cross+Rd+Memphis+TN', # depot
                       '1921+Elvis+Presley+Blvd+Memphis+TN',
                       '149+Union+Avenue+Memphis+TN',
                       '1034+Audubon+Drive+Memphis+TN',
                       '1532+Madison+Ave+Memphis+TN',
                       '706+Union+Ave+Memphis+TN',
                       '3641+Central+Ave+Memphis+TN',
                       '926+E+McLemore+Ave+Memphis+TN',
                       '4339+Park+Ave+Memphis+TN',
                       '600+Goodwyn+St+Memphis+TN',
                       '2000+North+Pkwy+Memphis+TN',
                       '262+Danny+Thomas+Pl+Memphis+TN',
                       '125+N+Front+St+Memphis+TN',
                       '5959+Park+Ave+Memphis+TN',
                       '814+Scott+St+Memphis+TN',
                       '1005+Tillman+St+Memphis+TN'
                      ]
  return data

def create_distance_matrix(data):
  """Return pairwise driving distances in metres, preserving address order."""
  addresses = data["addresses"]
  if not addresses:
    raise ValueError("Provide at least one address.")
  api_key = data.get("API_key", "").strip()
  if not api_key or api_key == "YOUR_API_KEY":
    raise ValueError("Set GOOGLE_MAPS_API_KEY to your Google Maps API key.")

  # Batch both dimensions: at most 25 addresses per side and 100 elements.
  distance_matrix = [[] for _ in addresses]
  for dest_start in range(0, len(addresses), 25):
    destinations = addresses[dest_start:dest_start + 25]
    max_rows = min(25, 100 // len(destinations))
    for origin_start in range(0, len(addresses), max_rows):
      origins = addresses[origin_start:origin_start + max_rows]
      response = send_request(origins, destinations, api_key)
      rows = build_distance_matrix(response)
      if len(rows) != len(origins) or any(
          len(row) != len(destinations) for row in rows
      ):
        raise ValueError("Google Maps returned an incomplete distance matrix.")
      for offset, row in enumerate(rows):
        distance_matrix[origin_start + offset].extend(row)
  return distance_matrix


def send_request(origin_addresses, dest_addresses, API_key):
  """Send a properly encoded Python 3 HTTP request."""
  params = urlencode({
      "units": "metric",
      "origins": "|".join(address.replace("+", " ") for address in origin_addresses),
      "destinations": "|".join(address.replace("+", " ") for address in dest_addresses),
      "key": API_key,
  })
  url = "https://maps.googleapis.com/maps/api/distancematrix/json?" + params
  try:
    with urlopen(url, timeout=30) as result:
      return json.load(result)
  except (URLError, TimeoutError):
    # Do not include the request URL, which contains the API key.
    raise RuntimeError("Google Maps request failed. Check your connection and API access.") from None
  except (ValueError, UnicodeError):
    raise ValueError("Google Maps returned an invalid JSON response.") from None


def build_distance_matrix(response):
  """Validate API statuses before extracting distances in metres."""
  if response.get("status") != "OK":
    raise ValueError(
        f"Google Maps API error: {response.get('status', 'missing status')}. "
        f"{response.get('error_message', '')}"
    )
  distance_matrix = []
  for i, row in enumerate(response["rows"]):
    distances = []
    for j, element in enumerate(row["elements"]):
      if element.get("status") != "OK":
        raise ValueError(
            f"No distance for batch origin {i}, destination {j}: "
            f"{element.get('status', 'missing status')}"
        )
      distances.append(element["distance"]["value"])
    distance_matrix.append(distances)
  return distance_matrix


def main():
  """Print the distance matrix as JSON."""
  try:
    distance_matrix = create_distance_matrix(create_data())
  except (ValueError, RuntimeError) as exc:
    print(f"Error: {exc}", file=sys.stderr)
    return 1
  print(json.dumps(distance_matrix, indent=2))
  return 0


if __name__ == "__main__":
  sys.exit(main())
