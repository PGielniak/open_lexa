# UDP v1


Port domyślny: 12345. Nagranie jest wysyłane **po zakończeniu**, porcjami do 1024 bajtów. ESP32 czeka na ACK każdej porcji; ponawia po 100 ms, maksymalnie 10 prób. Cała wysyłka ma limit 30 s. Odbiornik porządkuje fragmenty, nie transkrybuje niekompletnych nagrań i przez 120 s pamięta zakończone sesje, aby utracony końcowy ACK nie powielał STT.

Wszystkie liczby nagłówka są w network byte order; próbki pozostają PCM16LE.

| Pole | Bajty |
| --- | --- |
| Magic `OLX1` | 4 |
| Wspólny token | 16 |
| Losowy identyfikator sesji | 4 |
| Całkowita długość PCM | 4 |
| Numer porcji od zera | 4 |
| Długość danych tej porcji | 2 |
| PCM | 1–1024 |

ACK: `OLA1` (4) + token (16) + sesja (4) + numer porcji (4). Końcowy ACK oznacza przyjęcie do kolejki odbiornika, nie ukończenie STT. Kolejka jest ograniczona do 4 nagrań, a składanie do 4 sesji. Niepełne sesje wygasają po 5 s bez pakietów lub po 35 s od utworzenia. Duplikaty nie tworzą kolejnych zadań STT w obrębie cache bieżącego procesu. Restart odbiornika nie zachowuje kolejki/cache.

## Telemetria urządzenia (`OLT1`)

Co 30 s (oraz zaraz po połączeniu z Wi-Fi) ESP32 wysyła na ten sam port jeden datagram statusu, 76 bajtów, bez ACK i bez retransmisji. Nie jest wysyłany w trakcie nagrywania i wysyłki komendy. Odbiornik nie archiwizuje go; publikuje ostatnie wartości jako metryki `open_lexa_device_*` (zob. [`OBSERVABILITY.md`](OBSERVABILITY.md)). Układ musi być zgodny z `udp-receiver/src/open_lexa/device.py`.

| Pole | Bajty |
| --- | --- |
| Magic `OLT1` | 4 |
| Wspólny token | 16 |
| Wersja (`1`) | 1 |
| Uptime [s] | 4 |
| RSSI Wi-Fi [dBm], ze znakiem | 1 |
| Kanał Wi-Fi | 1 |
| `esp_reset_reason()` | 1 |
| Wolna pamięć wewnętrzna, minimum od startu, wolny PSRAM, wolny stos zadania audio [B] | 4 × 4 |
| Liczniki od startu: wybudzenia, wysłane nagrania, nieudane wysyłki, wybudzenia bez mowy, błędy nagrywania, rozłączenia Wi-Fi | 6 × 4 |
| Czas ostatniej wysyłki [ms] | 4 |
| Adres IPv4 urządzenia | 4 |

Etykieta `device` pochodzi z pola adresu w pakiecie, bo adres nadawcy UDP po SNAT jest adresem węzła.

## Adres odbiornika

`RECEIVER_IP` w firmware to **lokalny adres IPv4** odbiornika. Przy uruchomieniu w k3s może to być adres LAN dowolnego węzła — usługa `LoadBalancer` typu UDP jest publikowana przez k3s ServiceLB jako `hostPort` na każdym węźle. Adresy Tailscale widoczne w `status.loadBalancer.ingress` nie są potrzebne ESP32; Arduino nie musi mieć Tailscale. Szczegóły: [`docs/KUBERNETES.md`](KUBERNETES.md).

Zamiast adresu jednego węzła można użyć adresu pływającego: MetalLB w trybie L2 z `loadBalancerClass: metallb.io/metallb` i osobną usługą `LoadBalancer` z tą klasą (ServiceLB jej nie obsługuje). Adres musi leżeć w sieci, do której podłączone są wszystkie węzły, i poza pulą DHCP; gdy węzeł z adresem zniknie, MetalLB w kilka sekund ogłasza go z innego węzła. ESP32 może być w innej podsieci, jeśli router przekazuje ruch między nimi i uczy się ARP (np. MikroTik: `arp=enabled` na interfejsie, nie `reply-only`).

Uwaga: ServiceLB wykonuje SNAT ruchu LAN, więc opcja `--device-ip` nie działa w tym trybie. Token pozostaje jedynym filtrem nadawcy.

Transport jest przeznaczony do zaufanej sieci LAN: token filtruje przypadkowych nadawców, ale jest przesyłany jawnie i nie zapewnia szyfrowania ani ochrony przed podsłuchem/replay. Nie wystawiaj tego portu do internetu.
