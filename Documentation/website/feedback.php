<?php
require_once __DIR__ . '/feedback_lib.php';
ini_set('session.use_strict_mode', '1');
session_name('fml_feedback');
session_set_cookie_params(array('lifetime' => 0, 'path' => '/', 'secure' => !empty($_SERVER['HTTPS']) && $_SERVER['HTTPS'] !== 'off', 'httponly' => true, 'samesite' => 'Lax'));
session_start();
header('Cache-Control: no-store, max-age=0');
if (empty($_SESSION['csrf'])) $_SESSION['csrf'] = bin2hex(random_bytes(32));
$method = $_SERVER['REQUEST_METHOD'] ?? 'GET';
$success = $method === 'GET' && ($_GET['sent'] ?? '') === '1' && !empty($_SESSION['feedback_success']);
if ($success) unset($_SESSION['feedback_success']);
$values = array('kind' => 'Question', 'name' => '', 'email' => '', 'page' => substr(fml_feedback_string($_GET, 'page'), 0, 500), 'message' => '');
$errors = array();
if ($method === 'POST') {
    $success = false;
    foreach ($values as $key => $value) $values[$key] = fml_feedback_string($_POST, $key);
    $token = fml_feedback_string($_POST, 'csrf');
    if ($token === '' || !hash_equals($_SESSION['csrf'], $token)) $errors[] = 'This form has expired. Please reload it and try again.';
    if (!in_array($values['kind'], array('Question', 'Feedback', 'Correction'), true)) $errors[] = 'Choose a message type.';
    foreach (array('name' => 100, 'email' => 254, 'page' => 500, 'message' => 4000) as $key => $limit) {
        $length = preg_match_all('/./us', $values[$key]);
        if ($length === false || $length > $limit || preg_match('/[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]/', $values[$key])) $errors[] = 'Please check the ' . $key . ' field (maximum ' . $limit . ' characters).';
    }
    if ($values['message'] === '') $errors[] = 'Please write your question or feedback.';
    if ($values['email'] !== '' && (!filter_var($values['email'], FILTER_VALIDATE_EMAIL) || preg_match('/[\r\n]/', $values['email']))) $errors[] = 'Please enter a valid email address, or leave it blank.';
    if ((int) ($_SERVER['CONTENT_LENGTH'] ?? 0) > 65536 || fml_feedback_string($_POST, 'website') !== '') $errors[] = 'The submission could not be accepted.';
    if (!$errors && !empty($_SESSION['feedback_last_sent']) && time() - $_SESSION['feedback_last_sent'] < 60) {
        http_response_code(429);
        $errors[] = 'Please wait a minute before sending another message.';
    }
    if (!$errors) {
        try {
            $dir = fml_feedback_storage();
            if (!fml_feedback_rate_limit($dir, $_SERVER['REMOTE_ADDR'] ?? 'unknown')) {
                http_response_code(429);
                $errors[] = 'Too many messages have been submitted. Please try again later or use email.';
            } else {
                $entry = fml_feedback_store($dir, $values);
                $_SESSION['feedback_last_sent'] = time();
                $_SESSION['feedback_success'] = true;
                $_SESSION['csrf'] = bin2hex(random_bytes(32));
                session_write_close();
                fml_feedback_notify($entry);
                header('Location: feedback.php?sent=1', true, 303);
                exit;
            }
        } catch (Throwable $error) {
            error_log('FML feedback could not be saved');
            http_response_code(503);
            $errors[] = 'Your message could not be saved. Please try again or email h.a.winther@astro.uio.no.';
        }
    } elseif (http_response_code() !== 429) {
        http_response_code(422);
    }
} elseif ($method !== 'GET' && $method !== 'HEAD') {
    header('Allow: GET, HEAD, POST');
    http_response_code(405);
    $errors[] = 'Please use the form below to send a message.';
}
?>
<!DOCTYPE html>
<html lang="en-US"><head>
<?php include('head.php'); ?>
<title>Feedback and questions | FML</title>
<meta name="description" content="Ask a question, report a correction or share feedback about FML.">
<link rel="stylesheet" href="style/feedback.css?v=1">
</head><body>
<?php include('header.php'); ?>
<div class="page-wrap"><main id="main" class="site-main" role="main"><div class="container"><section class="site-feedback">
  <h1>Feedback and questions</h1>
  <p>Ask about FML, suggest an improvement, or report an error in the library or documentation.</p>
  <?php if ($success) { ?>
    <div class="feedback-status feedback-success" role="status"><h2>Thank you!</h2><p>Your message has been recorded.</p><p><a href="feedback.php">Send another message</a> or <a href="index.php">return to the homepage</a>.</p></div>
  <?php } else { ?>
    <?php if ($errors) { ?><div class="feedback-status feedback-error" role="alert" tabindex="-1"><h2>Please check your message</h2><ul><?php foreach ($errors as $error) { ?><li><?php echo fml_feedback_escape($error); ?></li><?php } ?></ul></div><?php } ?>
    <form method="post" action="feedback.php" accept-charset="UTF-8" class="feedback-form">
      <input type="hidden" name="csrf" value="<?php echo fml_feedback_escape($_SESSION['csrf']); ?>">
      <div class="feedback-trap" aria-hidden="true"><label>Leave this blank<input type="text" name="website" tabindex="-1" autocomplete="off"></label></div>
      <label for="feedback-kind">What would you like to send?</label>
      <select id="feedback-kind" name="kind"><?php foreach (array('Question', 'Feedback', 'Correction') as $kind) { ?><option value="<?php echo $kind; ?>"<?php if ($values['kind'] === $kind) echo ' selected'; ?>><?php echo $kind; ?></option><?php } ?></select>
      <div class="feedback-fields"><div><label for="feedback-name">Name <span>(optional)</span></label><input id="feedback-name" name="name" autocomplete="name" maxlength="100" value="<?php echo fml_feedback_escape($values['name']); ?>"></div>
      <div><label for="feedback-email">Email <span>(optional, for a reply)</span></label><input type="email" id="feedback-email" name="email" autocomplete="email" maxlength="254" value="<?php echo fml_feedback_escape($values['email']); ?>"></div></div>
      <label for="feedback-page">Page or topic <span>(optional)</span></label><input id="feedback-page" name="page" maxlength="500" placeholder="For example: FFT grids, an example or a documentation page" value="<?php echo fml_feedback_escape($values['page']); ?>">
      <br>
      <label for="feedback-message">Your message</label><textarea id="feedback-message" name="message" rows="9" required maxlength="4000" aria-describedby="feedback-message-help"><?php echo fml_feedback_escape($values['message']); ?></textarea>
      <p id="feedback-message-help" class="feedback-help">Up to 4,000 characters. You can include equations or small code snippets.</p>
      <p class="feedback-help">Messages are sent privately to Hans A. Winther and are not published. Add your email if you would like a reply.</p>
      <button type="submit" class="feedback-submit">Send message</button>
    </form>
  <?php } ?>
  <p class="feedback-alternatives">You can also <a href="mailto:h.a.winther@astro.uio.no">email Hans directly</a>.</p>
</section></div></main></div>
<?php include('footer.php'); ?>
</body></html>
