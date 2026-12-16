# Read the bearer token from stdin, never include it in command line arguments.
param(
    [Parameter(Mandatory)][datetime]$Day,
    [Parameter(Mandatory)][int]$Offset
)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$token = [Console]::ReadLine()
if (-not $token) { throw 'No Timepad token' }
$iso = $Day.ToString('yyyy-MM-dd')
$params = @{
    cities = 'Москва'
    starts_at_min = $iso + 'T00:00:00'
    starts_at_max = $iso + 'T23:59:59'
    limit = 100
    skip = $Offset
    fields = 'location,ends_at'
}
try {
    $response = Invoke-WebRequest -Uri 'https://api.timepad.ru/v1/events.json' -Method Get -Body $params -Headers @{Authorization="Bearer $token"} -MaximumRedirection 0 -TimeoutSec 40 -UseBasicParsing
    [Console]::Write($response.Content)
} catch {
    [Console]::Error.WriteLine('Timepad HTTP request failed')
    exit 1
}
