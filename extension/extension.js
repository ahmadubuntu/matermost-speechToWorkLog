import St from 'gi://St';
import Clutter from 'gi://Clutter';
import GObject from 'gi://GObject';
import GLib from 'gi://GLib';
import Gio from 'gi://Gio';

import { Extension } from 'resource:///org/gnome/shell/extensions/extension.js';
import * as Main from 'resource:///org/gnome/shell/ui/main.js';
import * as PanelMenu from 'resource:///org/gnome/shell/ui/panelMenu.js';
import * as PopupMenu from 'resource:///org/gnome/shell/ui/popupMenu.js';

const DBUS_NAME = 'com.matermost.WorkLog';
const DBUS_PATH = '/com/matermost/WorkLog';
const DBUS_INTERFACE = 'com.matermost.WorkLog';

const WorkLogIndicator = GObject.registerClass(
class WorkLogIndicator extends PanelMenu.Button {
    _init(extension) {
        super._init(0.0, 'WorkLog');

        this._extension = extension;
        this._state = 'disabled';
        this._message = '';

        this._icon = new St.Icon({
            icon_name: 'audio-input-microphone-symbolic',
            style_class: 'system-status-icon worklog-icon-disabled',
        });
        this.add_child(this._icon);

        this._statusItem = new PopupMenu.PopupMenuItem('Status: disabled', {
            reactive: false,
            style_class: 'worklog-status-label',
        });
        this.menu.addMenuItem(this._statusItem);

        this.menu.addMenuItem(new PopupMenu.PopupSeparatorMenuItem());

        this._toggleItem = new PopupMenu.PopupMenuItem('Enable listening');
        this._toggleItem.connect('activate', () => this._toggle());
        this.menu.addMenuItem(this._toggleItem);

        this._refreshItem = new PopupMenu.PopupMenuItem('Refresh status');
        this._refreshItem.connect('activate', () => this._refreshStatus());
        this.menu.addMenuItem(this._refreshItem);

        this._configItem = new PopupMenu.PopupMenuItem('Wake / stop: (daemon config)');
        this._configItem.reactive = false;
        this.menu.addMenuItem(this._configItem);
        this._loadConfigHint();

        this._connectDbus();
        this._refreshStatus();
        this._pollId = GLib.timeout_add_seconds(GLib.PRIORITY_DEFAULT, 5, () => {
            this._refreshStatus();
            return GLib.SOURCE_CONTINUE;
        });
    }

    _getProxy() {
        try {
            const proxy = Gio.DBusProxy.new_sync(
                Gio.bus_get_sync(Gio.BusType.SESSION, null),
                Gio.DBusProxyFlags.NONE,
                null,
                DBUS_NAME,
                DBUS_PATH,
                DBUS_INTERFACE,
                null,
            );
            return proxy;
        } catch (e) {
            log(`WorkLog: D-Bus proxy unavailable: ${e}`);
            return null;
        }
    }

    _connectDbus() {
        try {
            this._dbus = Gio.DBusConnection.new_sync(
                Gio.bus_get_sync(Gio.BusType.SESSION, null),
                Gio.DBusConnectionFlags.NONE,
                null,
            );
            this._dbus.signal_subscribe(
                DBUS_NAME,
                DBUS_INTERFACE,
                'StatusChanged',
                DBUS_PATH,
                null,
                Gio.DBusSignalFlags.NONE,
                (_conn, _sender, _path, _iface, _signal, params) => {
                    const [state, message] = params.deep_unpack();
                    this._applyStatus(state, message);
                },
            );
        } catch (e) {
            log(`WorkLog: D-Bus subscribe failed: ${e}`);
        }
    }

    async _call(method, params = null) {
        const proxy = this._getProxy();
        if (!proxy)
            return null;
        try {
            if (params)
                return await proxy.call(method, params, Gio.DBusCallFlags.NONE, -1, null);
            return await proxy.call(method, null, Gio.DBusCallFlags.NONE, -1, null);
        } catch (e) {
            log(`WorkLog: D-Bus call ${method} failed: ${e}`);
            Main.notify('WorkLog', `Daemon unavailable — is worklog-daemon running?`);
            return null;
        }
    }

    _loadConfigHint() {
        const proxy = this._getProxy();
        if (!proxy)
            return;
        proxy.call(
            'GetConfig',
            null,
            Gio.DBusCallFlags.NONE,
            -1,
            null,
            (_obj, res) => {
                try {
                    const reply = proxy.call_finish(res);
                    const [wake, stop] = reply.deep_unpack();
                    this._configItem.label.text = `Wake: "${wake}" / Stop: "${stop}"`;
                } catch (_e) {
                    this._configItem.label.text = 'Edit ~/.config/worklog-daemon/settings.toml';
                }
            },
        );
    }

    _refreshStatus() {
        const proxy = this._getProxy();
        if (!proxy) {
            this._applyStatus('disabled', 'Daemon not running');
            return;
        }
        proxy.call(
            'GetStatus',
            null,
            Gio.DBusCallFlags.NONE,
            -1,
            null,
            (_obj, res) => {
                try {
                    const reply = proxy.call_finish(res);
                    const [state, message] = reply.deep_unpack();
                    this._applyStatus(state, message);
                } catch (e) {
                    this._applyStatus('disabled', 'Daemon not running');
                }
            },
        );
    }

    _applyStatus(state, message) {
        this._state = state;
        this._message = message || '';

        this._statusItem.label.text = `Status: ${state}${message ? ` — ${message}` : ''}`;
        this._toggleItem.label.text = state === 'disabled' ? 'Enable listening' : 'Disable listening';

        this._icon.remove_style_class_name('worklog-icon-disabled');
        this._icon.remove_style_class_name('worklog-icon-idle');
        this._icon.remove_style_class_name('worklog-icon-recording');
        this._icon.remove_style_class_name('worklog-icon-busy');

        if (state === 'disabled' || state === 'error')
            this._icon.add_style_class_name('worklog-icon-disabled');
        else if (state === 'recording')
            this._icon.add_style_class_name('worklog-icon-recording');
        else if (state === 'idle')
            this._icon.add_style_class_name('worklog-icon-idle');
        else
            this._icon.add_style_class_name('worklog-icon-busy');
    }

    _toggle() {
        const proxy = this._getProxy();
        if (!proxy) {
            Main.notify('WorkLog', 'Start the daemon: systemctl --user start worklog-daemon');
            return;
        }
        proxy.call(
            'Toggle',
            null,
            Gio.DBusCallFlags.NONE,
            -1,
            null,
            (_obj, res) => {
                try {
                    proxy.call_finish(res);
                    this._refreshStatus();
                } catch (e) {
                    log(`WorkLog: Toggle failed: ${e}`);
                }
            },
        );
    }

    destroy() {
        if (this._pollId) {
            GLib.source_remove(this._pollId);
            this._pollId = null;
        }
        super.destroy();
    }
});

export default class WorkLogTrayExtension extends Extension {
    enable() {
        this._indicator = new WorkLogIndicator(this);
        Main.panel.addToStatusArea('worklog-tray', this._indicator);
    }

    disable() {
        if (this._indicator) {
            this._indicator.destroy();
            this._indicator = null;
        }
    }
}
