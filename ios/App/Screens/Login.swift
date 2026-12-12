import AuscultKit
import SwiftUI
import UIKit

/// Login: the server is checked first (and iOS asks for the local network here, not in the middle of something), the consent box,
/// one button (WhatsApp), a short wait while the server sees the message, a moment of success, the chat.
struct LoginFlow: View {
    @Environment(AppModel.self) private var app
    @Environment(\.openURL) private var openURL
    @Environment(\.scenePhase) private var phase
    @AppStorage("consent.version") private var consentVersion = ""
    @State private var sheet: LoginSheet? = nil

    enum LoginSheet: String, Identifiable {
        case demo, server, terms, privacy
        var id: String { rawValue }
    }

    var body: some View {
        let login = app.login
        let consent = Binding(get: { consentVersion == Legal.version }, set: { consentVersion = $0 ? Legal.version : "" })
        Group {
            switch login.phase {
            case .idle, .starting, .failed:
                Start(consent: consent, sheet: $sheet) {
                    Task { if let url = await login.start() { openURL(url) } }
                }
            case .waiting:
                Waiting()
            case .confirmed(let phone):
                Confirmed(phone: phone)
            }
        }
        .animation(.easeInOut(duration: 0.25), value: login.phase)
        .task { await login.watchServer() }
        .onChange(of: phase) { _, now in
            // back from the local network prompt or from Settings: look again at once
            if now == .active, case .unreachable = login.reach { Task { await login.checkServer(quiet: true) } }
        }
        .sheet(item: $sheet) { s in
            switch s {
            case .demo: DemoSheet()
            case .server: ServerSheet { Task { await login.checkServer() } }
            case .terms: LegalSheet(document: Legal.terms)
            case .privacy: LegalSheet(document: Legal.privacy)
            }
        }
    }
}

private struct Backdrop: View {
    var body: some View {
        RadialGradient(colors: [Palette.brand2.opacity(0.16), Palette.brand2.opacity(0)], center: UnitPoint(x: 0.5, y: 0.35), startRadius: 0, endRadius: 320)
            .ignoresSafeArea()
    }
}

private struct Start: View {
    @Environment(AppModel.self) private var app
    @Binding var consent: Bool
    @Binding var sheet: LoginFlow.LoginSheet?
    let whatsapp: () -> Void

    init(consent: Binding<Bool>, sheet: Binding<LoginFlow.LoginSheet?>, whatsapp: @escaping () -> Void) {
        _consent = consent
        _sheet = sheet
        self.whatsapp = whatsapp
    }

    var body: some View {
        let login = app.login
        let busy = login.phase == .starting
        let options = login.options
        GeometryReader { g in
          ZStack {
            Backdrop()
            ScrollView {
                VStack(spacing: 0) {
                    HStack { Spacer(); LanguageSwitch() }.padding(.top, 8)
                    Spacer(minLength: 24)
                    VStack(spacing: 0) {
                        Logo(size: 64)
                            .frame(width: 112, height: 112)
                            .background(Palette.card, in: RoundedRectangle(cornerRadius: 36, style: .continuous))
                            .shadow(color: Palette.shadow.opacity(0.08), radius: 16, y: 8)
                            .onLongPressGesture(minimumDuration: 1) { sheet = .server }
                            .accessibilityAddTraits(.isButton)
                            .accessibilityHint(L("Удерживайте, чтобы указать адрес сервера"))
                            .padding(.bottom, 32)
                        Text("Tyńda").font(Typo.serifItalic(44)).tracking(-1).foregroundStyle(Palette.ink)
                        Text(L("Проверка сердца по записи стетоскопа. Слушают обученные модели, расспрашивает и подсказывает, что делать, ИИ-помощник."))
                            .font(Typo.sans(17)).foregroundStyle(Palette.ink2).multilineTextAlignment(.center)
                            .frame(maxWidth: 320).padding(.top, 12)
                        PulseLine().frame(width: 220, height: 40).padding(.top, 32)
                    }
                    .riseIn()
                    Spacer(minLength: 32)
                    VStack(spacing: 12) {
                        ReachBanner(server: { sheet = .server })
                        if case .failed(let text) = login.phase {
                            Text(text).font(Typo.sans(14)).foregroundStyle(Palette.urgent).multilineTextAlignment(.center)
                        }
                        VStack(alignment: .leading, spacing: 4) {
                            CheckRow(on: $consent) {
                                Text(Legal.consentLine).font(Typo.sans(14)).foregroundStyle(Palette.ink2).multilineTextAlignment(.leading)
                            }
                            HStack(spacing: 20) {             // outside the box's button: a button inside a button never gets the tap
                                Button(L("Условия")) { sheet = .terms }
                                Button(L("Обработка данных")) { sheet = .privacy }
                            }
                            .font(Typo.sans(14, .semibold)).foregroundStyle(Palette.brand).buttonStyle(.plain)
                            .frame(minHeight: 32).padding(.leading, 36)
                        }
                        .padding(.vertical, 4)
                        if options?.isMock == true {
                            // TEMPORARY test login (server AUTH_MOCK=1): the server's test number, no WhatsApp. Remove before release.
                            Button { Task { await login.mock() } } label: {
                                HStack(spacing: 10) {
                                    if busy { ProgressView().tint(.white) } else { Image(systemName: "arrow.right.circle.fill") }
                                    Text(L("Войти"))
                                }
                            }
                            .buttonStyle(FilledButton(color: Palette.brand))
                            .disabled(busy || !consent)
                            .opacity(consent ? 1 : 0.5)
                            Text(consent ? L("Тестовый вход: номер подставит сервер, WhatsApp не нужен.") : L("Отметьте согласие, чтобы войти."))
                                .font(Typo.small).foregroundStyle(Palette.ink3).multilineTextAlignment(.center)
                        } else {
                            Button(action: whatsapp) {
                                HStack(spacing: 10) {
                                    if busy { ProgressView().tint(.white) } else { Image(systemName: "message.fill") }
                                    Text(L("Войти через WhatsApp"))
                                }
                            }
                            .buttonStyle(FilledButton(color: Palette.wa))
                            .disabled(busy || !consent || options?.whatsapp != true)
                            .opacity(consent && options?.whatsapp == true ? 1 : 0.5)
                            Text(consent ? L("Откроется WhatsApp с готовым сообщением. Просто отправьте его.") : L("Отметьте согласие, чтобы войти."))
                                .font(Typo.small).foregroundStyle(Palette.ink3).multilineTextAlignment(.center)
                        }
                        if options?.demo == true {
                            Button(L("Войти по демо-коду")) { sheet = .demo }
                                .font(Typo.sans(15, .medium)).foregroundStyle(consent ? Palette.ink2 : Palette.ink3)
                                .frame(minHeight: 44).disabled(!consent)
                        }
                    }
                    .riseIn(delay: 0.15)
                }
                .padding(.horizontal, 28).padding(.bottom, 16)
                .frame(minHeight: g.size.height)
            }
            .scrollBounceBehavior(.basedOnSize)
          }
        }
    }
}

/// Whether the server can be reached; said at once, with what to do, not after a tap on the login button.
private struct ReachBanner: View {
    @Environment(AppModel.self) private var app
    let server: () -> Void

    var body: some View {
        let login = app.login
        switch login.reach {
        case .unknown, .checking:
            HStack(spacing: 8) {
                ProgressView().controlSize(.small)
                Text(L("Подключаемся к серверу…")).font(Typo.small).foregroundStyle(Palette.ink3)
            }
            .frame(minHeight: 32)
        case .unreachable(let text):
            VStack(alignment: .leading, spacing: 8) {
                Label(L("Нет связи с сервером"), systemImage: "wifi.slash").font(Typo.sans(15, .semibold)).foregroundStyle(Palette.ink)
                Text(text).font(Typo.sans(13)).foregroundStyle(Palette.ink2).fixedSize(horizontal: false, vertical: true)
                Text(ServerURL.label(ServerAddress.current)).font(Typo.mono(12)).foregroundStyle(Palette.ink3)
                HStack(spacing: 8) {
                    Button(L("Повторить")) { Task { await login.checkServer() } }.buttonStyle(GhostButton())
                    Button(L("Адрес сервера"), action: server).buttonStyle(GhostButton())
                }
                .padding(.top, 4)
            }
            .padding(16)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Palette.card, in: RoundedRectangle(cornerRadius: 20, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: 20, style: .continuous).strokeBorder(Palette.ink4))
            .transition(.opacity.combined(with: .move(edge: .bottom)))
        case .ok(let o):
            if !o.whatsapp && !o.isMock {
                Label(o.demo ? L("Вход через WhatsApp сейчас недоступен. Можно войти по демо-коду.")
                             : L("Вход через WhatsApp сейчас недоступен. Попробуйте через несколько минут."), systemImage: "clock")
                    .font(Typo.sans(13)).foregroundStyle(Palette.ink2).padding(12).frame(maxWidth: .infinity, alignment: .leading)
                    .background(Palette.paper2, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
            }
        }
    }
}

private struct PulseLine: View {
    @State private var drawn: CGFloat = 0
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    var body: some View {
        Canvas { ctx, s in
            var p = Path()
            let pts: [(CGFloat, CGFloat)] = [(0, 20), (70, 20), (78, 6), (88, 34), (97, 12), (103, 20), (220, 20)]
            p.move(to: CGPoint(x: pts[0].0 * s.width / 220, y: pts[0].1))
            for q in pts.dropFirst() { p.addLine(to: CGPoint(x: q.0 * s.width / 220, y: q.1)) }
            ctx.stroke(p.trimmedPath(from: 0, to: drawn), with: .color(Palette.brand.opacity(0.35)),
                       style: StrokeStyle(lineWidth: 2, lineCap: .round, lineJoin: .round))
        }
        .onAppear {
            if reduceMotion { drawn = 1 } else { withAnimation(.easeOut(duration: 1.6).delay(0.3)) { drawn = 1 } }
        }
        .accessibilityHidden(true)
    }
}

private struct Waiting: View {
    @Environment(AppModel.self) private var app
    @Environment(\.openURL) private var openURL
    @State private var copied = false

    var body: some View {
        let login = app.login
        ZStack {
            Backdrop()
            VStack(spacing: 0) {
                Spacer()
                Logo(size: 44).frame(width: 80, height: 80)
                    .background(Palette.card, in: RoundedRectangle(cornerRadius: 26, style: .continuous)).padding(.bottom, 24)
                VStack(alignment: .leading, spacing: 4) {
                    Text(L("Подтверждаем номер")).font(Typo.serif(22))
                    Text(L("Отправьте сообщение в WhatsApp, мы его сразу увидим.")).font(Typo.small).foregroundStyle(Palette.ink3)
                    VStack(spacing: 0) {
                        Step(state: .done, number: 1, text: L("WhatsApp открыт"))
                        Divider1()
                        Step(state: .now, number: 2, text: L("Ждём ваше сообщение…"))
                        Divider1()
                        Step(state: .later, number: 3, text: L("Вход в приложение"))
                    }
                    .padding(.top, 12)
                    TimelineView(.periodic(from: .now, by: 1)) { _ in
                        let left = login.secondsLeft
                        Label(L("Код {0} · {1}:{2}", login.code ?? "", left / 60, String(format: "%02d", left % 60)), systemImage: "lock.fill")
                            .font(Typo.mono(14)).padding(.horizontal, 12).padding(.vertical, 6)
                            .background(Palette.paper2, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                            .padding(.top, 12)
                            .accessibilityLabel(L("Код {0}, осталось {1} секунд", login.code ?? "", left))
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .cardStyle(radius: 24, padding: 24)
                if let s = login.started {
                    // WhatsApp on another phone, or the message did not go: the same text can be sent by hand
                    Button {
                        UIPasteboard.general.string = s.text
                        copied = true
                    } label: {
                        Text(copied ? L("Скопировано. Отправьте этот текст на +{0}", s.number)
                                    : L("Не открылся WhatsApp? Скопируйте сообщение и отправьте его на +{0}", s.number))
                            .font(Typo.small).foregroundStyle(Palette.ink3).multilineTextAlignment(.center)
                    }
                    .buttonStyle(.plain).padding(.top, 16)
                    .sensoryFeedback(.success, trigger: copied)
                }
                Spacer()
                Button { if let url = login.link { openURL(url) } } label: {
                    HStack(spacing: 10) { Image(systemName: "message.fill"); Text(L("Открыть WhatsApp ещё раз")) }
                }
                .buttonStyle(FilledButton(color: Palette.wa))
                Button(L("Отмена")) { login.cancel() }.font(Typo.small).foregroundStyle(Palette.ink3).frame(minHeight: 44).padding(.top, 8)
            }
            .padding(.horizontal, 32).padding(.bottom, 16)
        }
        .task { await login.waitForConfirmation() }
    }
}

struct Step: View {
    enum Mode { case done, now, later }
    let state: Mode
    let number: Int
    let text: String
    @State var spin = false                  // not private: the view is built from other files, and a private state would hide its init

    var body: some View {
        HStack(spacing: 12) {
            ZStack {
                switch state {
                case .done:
                    Circle().fill(Palette.ok)
                    Image(systemName: "checkmark").font(.system(size: 12, weight: .heavy)).foregroundStyle(.white)
                case .now:
                    Circle().trim(from: 0, to: 0.75).stroke(Palette.brand, lineWidth: 1.5).rotationEffect(.degrees(spin ? 360 : 0))
                        .onAppear { withAnimation(.linear(duration: 1).repeatForever(autoreverses: false)) { spin = true } }
                case .later:
                    Circle().stroke(Palette.ink4, lineWidth: 1.5)
                    Text("\(number)").font(Typo.mono(12)).foregroundStyle(Palette.ink3)
                }
            }
            .frame(width: 26, height: 26)
            Text(text).font(Typo.sans(15, state == .now ? .medium : .regular)).foregroundStyle(state == .now ? Palette.ink : Palette.ink2)
            Spacer()
        }
        .padding(.vertical, 10)
    }
}

private struct Confirmed: View {
    let phone: String
    @State private var pop = false
    var body: some View {
        VStack(spacing: 0) {
            Spacer()
            Image(systemName: "checkmark").font(.system(size: 44, weight: .bold)).foregroundStyle(.white)
                .frame(width: 96, height: 96).background(Palette.ok, in: Circle())
                .background(Circle().fill(Palette.ok.opacity(0.1)).padding(-12)).background(Circle().fill(Palette.ok.opacity(0.05)).padding(-28))
                .scaleEffect(pop ? 1 : 0.4).opacity(pop ? 1 : 0)
            Text(L("Номер подтверждён")).font(Typo.serif(30)).padding(.top, 48)
            Text(Texts.maskedPhone(phone)).font(Typo.mono(14)).foregroundStyle(Palette.ink3).padding(.top, 4)
            Spacer()
        }
        .onAppear { withAnimation(.spring(response: 0.45, dampingFraction: 0.55)) { pop = true } }
        .sensoryFeedback(.success, trigger: pop)
    }
}

private struct DemoSheet: View {
    @Environment(AppModel.self) private var app
    @State private var code = ""
    @FocusState private var focused: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text(L("Вход по демо-коду")).font(Typo.serif(24))
            Text(L("Для показа и проверки приложения без WhatsApp. Код задаётся на сервере.")).font(Typo.small).foregroundStyle(Palette.ink3)
            TextField(L("Код"), text: $code).keyboardType(.numberPad).textContentType(.oneTimeCode).font(Typo.mono(20)).focused($focused)
                .padding(14).background(Palette.card, in: RoundedRectangle(cornerRadius: 14)).overlay(RoundedRectangle(cornerRadius: 14).strokeBorder(Palette.ink4))
            if case .failed(let t) = app.login.phase { Text(t).font(Typo.small).foregroundStyle(Palette.urgent) }
            Button { Task { await app.login.demo(code: code) } } label: {
                HStack(spacing: 8) {
                    if app.login.phase == .starting { ProgressView().tint(Palette.paper) }
                    Text(L("Войти"))
                }
            }
            .buttonStyle(FilledButton(color: Palette.ink, foreground: Palette.paper, height: 52))
            .disabled(code.isEmpty || app.login.phase == .starting)
        }
        .padding(24)
        .background(Palette.paper)
        .fitSheet(estimate: 320)
        .onAppear { focused = true }
    }
}

/// Where the server is: an IP in this Wi-Fi during a defence, a domain in production. Checked before it is saved.
struct ServerSheet: View {
    @Environment(\.dismiss) private var dismiss
    let saved: () -> Void
    @State var text = ServerAddress.isCustom ? ServerURL.label(ServerAddress.current) : ""     // not private: built from other files
    @State var problem: String? = nil
    @State var checking = false

    var body: some View {
        let url = ServerURL.normalize(text)
        VStack(alignment: .leading, spacing: 14) {
            Text(L("Адрес сервера")).font(Typo.serif(24))
            Text(L("Компьютер с сервером Tyńda в этой же сети Wi-Fi, например 192.168.1.5. Порт 8000 добавится сам."))
                .font(Typo.small).foregroundStyle(Palette.ink3).fixedSize(horizontal: false, vertical: true)
            TextField(ServerURL.label(ServerAddress.builtIn), text: $text)
                .textInputAutocapitalization(.never).autocorrectionDisabled().keyboardType(.URL).font(Typo.mono(17))
                .padding(14).background(Palette.card, in: RoundedRectangle(cornerRadius: 14)).overlay(RoundedRectangle(cornerRadius: 14).strokeBorder(Palette.ink4))
                .onChange(of: text) { _, _ in problem = nil }
            if let url, !text.isEmpty {
                Text(L("Будет: {0}", url.absoluteString)).font(Typo.mono(12)).foregroundStyle(Palette.ink3)
            } else if !text.isEmpty {
                Text(L("Это не похоже на адрес.")).font(Typo.small).foregroundStyle(Palette.signs)
            }
            if let problem { Text(problem).font(Typo.small).foregroundStyle(Palette.urgent).fixedSize(horizontal: false, vertical: true) }
            Button { Task { await save(text.isEmpty ? ServerAddress.builtIn : url) } } label: {
                HStack(spacing: 8) {
                    if checking { ProgressView().tint(Palette.paper) }
                    Text(checking ? L("Проверяем…") : L("Проверить и сохранить"))
                }
            }
            .buttonStyle(FilledButton(color: Palette.ink, foreground: Palette.paper, height: 52))
            .disabled(checking || (!text.isEmpty && url == nil))
            if ServerAddress.isCustom {
                Button(L("Вернуть адрес из сборки ({0})", ServerURL.label(ServerAddress.builtIn))) { ServerAddress.set(nil); saved(); dismiss() }
                    .font(Typo.small).foregroundStyle(Palette.ink3).frame(maxWidth: .infinity, minHeight: 44)
            }
        }
        .padding(24)
        .background(Palette.paper)
        .fitSheet(estimate: 360)
    }

    private func save(_ url: URL?) async {
        guard let url else { return }
        checking = true
        defer { checking = false }
        if let p = await ServerAddress.check(url) { problem = p; return }
        ServerAddress.set(url)
        saved()
        dismiss()
    }
}

/// Face ID before the chats.
struct LockView: View {
    @Environment(AppLock.self) private var lock
    var body: some View {
        ZStack {
            Palette.paper.ignoresSafeArea()
            VStack(spacing: 24) {
                Logo(size: 64)
                Text(L("Tyńda заблокирован")).font(Typo.serif(24))
                Button { Task { await lock.unlock() } } label: { Label(L("Открыть по Face ID"), systemImage: "faceid") }
                    .buttonStyle(FilledButton(color: Palette.ink, foreground: Palette.paper, height: 52)).padding(.horizontal, 48)
            }
        }
        .task { await lock.unlock() }
    }
}
