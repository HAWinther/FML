<?php
// PHP >=7.3. Submission data belongs outside the public site directory.
function fml_feedback_escape($text) {
    return htmlspecialchars($text, ENT_QUOTES | ENT_SUBSTITUTE, 'UTF-8');
}
function fml_feedback_string($input, $key) {
    return isset($input[$key]) && is_string($input[$key]) ? trim($input[$key]) : '';
}
function fml_feedback_storage() {
    $dir = getenv('FML_FEEDBACK_DATA_DIR') ?: dirname(__DIR__) . '/fml_feedback_data';
    if (!is_dir($dir) && !@mkdir($dir, 0700, true) && !is_dir($dir)) {
        throw new RuntimeException('Feedback storage unavailable');
    }
    $resolved = realpath($dir);
    $public = realpath(__DIR__);
    if ($resolved === false || $resolved === $public || strpos($resolved, $public . DIRECTORY_SEPARATOR) === 0) {
        throw new RuntimeException('Feedback storage must be outside the public site');
    }
    // Also deny access if a parent directory is accidentally served by Apache.
    if (!file_exists($resolved . '/.htaccess')) {
        if (@file_put_contents($resolved . '/.htaccess', "Require all denied\n", LOCK_EX) === false) {
            throw new RuntimeException('Cannot protect feedback storage');
        }
    }
    return $resolved;
}
function fml_feedback_rate_limit($dir, $address) {
    $keyFile = @fopen($dir . '/rate-key', 'c+');
    if (!$keyFile || !flock($keyFile, LOCK_EX)) throw new RuntimeException('Rate-limit storage unavailable');
    try {
        $secret = stream_get_contents($keyFile);
        if (strlen($secret) !== 32) {
            $secret = random_bytes(32);
            rewind($keyFile);
            if (!ftruncate($keyFile, 0) || fwrite($keyFile, $secret) !== 32 || !fflush($keyFile)) throw new RuntimeException('Cannot initialize rate limit');
            @chmod($dir . '/rate-key', 0600);
        }
    } finally { flock($keyFile, LOCK_UN); fclose($keyFile); }
    $path = $dir . '/rate-' . hash_hmac('sha256', $address, $secret) . '.json';
    $file = @fopen($path, 'c+');
    if (!$file || !flock($file, LOCK_EX)) throw new RuntimeException('Rate-limit storage unavailable');
    try {
        $now = time();
        $times = json_decode(stream_get_contents($file), true);
        $times = is_array($times) ? array_values(array_filter($times, function ($t) use ($now) { return is_int($t) && $t > $now - 3600; })) : array();
        if (count($times) >= 20) return false;
        $times[] = $now;
        $data = json_encode($times);
        rewind($file);
        if (!ftruncate($file, 0) || fwrite($file, $data) !== strlen($data) || !fflush($file)) throw new RuntimeException('Cannot save rate limit');
        @chmod($path, 0600);
        return true;
    } finally { flock($file, LOCK_UN); fclose($file); }
}
function fml_feedback_store($dir, $values) {
    $entry = array_merge(array('site' => 'FML', 'id' => bin2hex(random_bytes(8)), 'created_utc' => gmdate('c')), $values);
    $line = json_encode($entry, JSON_UNESCAPED_UNICODE | JSON_UNESCAPED_SLASHES | JSON_THROW_ON_ERROR) . "\n";
    $path = $dir . '/messages.jsonl';
    $file = @fopen($path, 'ab');
    if (!$file || !flock($file, LOCK_EX)) throw new RuntimeException('Cannot save feedback');
    try {
        if (fwrite($file, $line) !== strlen($line) || !fflush($file)) throw new RuntimeException('Cannot save feedback');
        @chmod($path, 0600);
    } finally { flock($file, LOCK_UN); fclose($file); }
    return $entry;
}
function fml_feedback_notify($entry) {
    $to = getenv('FML_FEEDBACK_EMAIL');
    if ($to === false) $to = 'h.a.winther@astro.uio.no';
    if ($to === '') return; // Explicitly disable notifications; messages are still saved.
    $from = getenv('FML_FEEDBACK_FROM') ?: 'noreply@wintherscoming.no';
    if (!filter_var($to, FILTER_VALIDATE_EMAIL) || !filter_var($from, FILTER_VALIDATE_EMAIL) || preg_match('/[\r\n]/', $to . $from)) {
        error_log('FML feedback notification address is invalid');
        return;
    }
    $body = "New FML " . strtolower($entry['kind']) . "\nReference: " . $entry['id'] . "\nReceived: " . $entry['created_utc'] . "\n\n";
    $body .= 'Name: ' . ($entry['name'] ?: 'Not provided') . "\nEmail: " . ($entry['email'] ?: 'Not provided') . "\nPage / topic: " . ($entry['page'] ?: 'Not provided') . "\n\n" . $entry['message'] . "\n";
    $headers = "From: FML <" . $from . ">\r\nContent-Type: text/plain; charset=UTF-8\r\nMIME-Version: 1.0";
    if ($entry['email'] !== '') $headers .= "\r\nReply-To: " . $entry['email'];
    try {
        $sent = function_exists('mail') && @mail($to, 'FML ' . $entry['kind'] . ' [' . $entry['id'] . ']', $body, $headers);
        if (!$sent) error_log('FML feedback notification failed: ' . $entry['id']);
    } catch (Throwable $error) {
        error_log('FML feedback notification failed: ' . $entry['id']);
    }
}
